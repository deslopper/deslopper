"""Detect and rewrite with every classical artifact.

For one passage (a unit of a document, with the whole document as context):
  1. score the passage with every loaded artifact (artifacts/plugins);
  2. code edits that need no model (era_lexicon.code_edits): semicolons between full clauses, "rather than" before a
     noun phrase, "We therefore", summary openers, "Table N reports", "substantially" + comparative;
  3. select at most K targets (default 8): each artifact proposes its top targets (at most 2), and slots are filled
     round-robin across artifacts in order of each artifact's strongest finding, so no single artifact takes the list;
  4. one editor request (code_llm) or N independent requests (best_of_n) carrying the targets with their examples and
     the whole document in a cached prefix; in span mode only the marked sentences may change;
  5. content contract (preservation contract, deleted-sentence check, evidential-verb classes, term protection);
     up to 2 repair requests (code_llm); then failing sentences are reverted to the original;
  6. best_of_n keeps the passing candidate with the best suite score = share of targets met - 0.25 x mean artifact
     distance (each artifact's distance from the human reference, capped at 3);
  7. coverage per artifact: fired (a finding beyond its threshold on the original), targeted (a target reached the
     editor), moved (its distance fell from the original to the final text).
The editor is any callable provider(prefix, suffix) -> {"text": ..., "cost_usd": ...}.
"""
import difflib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

from . import native_rewrite as nr
from . import candidate_selector as selector
from . import era_lexicon as el
from .artifacts import sentences as _sents

WE = re.compile(r"\b(we|our|us)\b", re.I)

FORMAT = """Return exactly this, nothing after <<<END>>>:
<<<EDITED>>>
<the edited passage, one paragraph>
<<<END>>>
CHANGES:
- T<n>: <what you changed for that target, or why no edit was possible without changing the content>"""
FORMAT_SPAN = """Return exactly this, one line per marked sentence, nothing after <<<END>>>:
<<<EDITED>>>
R1: <replacement for R1, one or more sentences on one line>
R2: <replacement for R2>
...
<<<END>>>"""


def changed(a, b):
    A, B = re.findall(r"\w+", a.lower()), re.findall(r"\w+", b.lower())
    sm = difflib.SequenceMatcher(None, A, B, autojunk=False)
    return round(1 - sum(x.size for x in sm.get_matching_blocks()) / max(1, len(A)), 3)


def contract(orig, new, protected=(), own_work=None, paper_words=None):
    """Preservation contract + deleted-sentence check (rules file) + term protection. Optional exemptions (the
    loop's, narrowed): an added we/our/us in a sentence whose original is about the authors' own work (own_work regex),
    and an added name that already occurs in the document (paper_words counts)."""
    out, ex = [], []
    osents = nr.sentences(orig)
    for p in nr.paragraph_problems(orig, new):
        m, ad = p.get("missing") or {}, p.get("added") or {}
        if own_work is not None and p["category"] == "agency" and not m and isinstance(ad, dict) and set(ad) <= {"AUTHOR"}:
            bad = []
            for s in nr.sentences(new):
                if WE.search(s) and osents:
                    o = max(osents, key=lambda x: nr._overlap(s, x))
                    if len(WE.findall(s)) > len(WE.findall(o)) and not own_work.search(o): bad.append(s[:80])
            if not bad: ex.append("added we/our in a sentence about the authors' own work"); continue
        if paper_words is not None and p["category"] == "names" and not m and isinstance(ad, dict) and all(paper_words.get(w.lower(), 0) >= 1 for w in ad):
            ex.append("added name already in the document: " + ",".join(ad)); continue
        out.append(p)
    for t in sorted(protected):
        pat = r"(?<![\w-])%s(?![\w-])" % re.escape(t.lower())
        a, b = len(re.findall(pat, orig.lower())), len(re.findall(pat, new.lower()))
        if b < a: out.append({"category": "protected term", "term": t, "original": a, "new": b})
    return out, ex


def revert(orig, cand, check):
    """Greedy sentence revert driven by check(orig, text) -> problems (same mapping as native_rewrite.revert_offending)."""
    pr, ex = check(orig, cand)
    if not pr: return cand, pr, ex, 0
    S, C = nr.sentences(orig), nr.sentences(cand)
    if not S or not C: return orig, [], [], len(S)
    owner = [max(range(len(S)), key=lambda j: nr._overlap(c, S[j])) for c in C]
    rev = set()
    def render():
        out, done = [], set(); orph = sorted(j for j in rev if j not in owner); oi = 0
        for i, c in enumerate(C):
            j = owner[i]
            while oi < len(orph) and orph[oi] < j: out.append(S[orph[oi]]); oi += 1
            if j in rev:
                if j not in done: out.append(S[j]); done.add(j)
            else: out.append(c)
        out.extend(S[k] for k in orph[oi:]); return " ".join(out)
    cur = len(pr)
    while cur:
        best = None
        for j in sorted(set(range(len(S))) - rev):
            rev.add(j); n = len(check(orig, render())[0]); rev.discard(j)
            if best is None or n < best[0]: best = (n, j)
        if best is None or best[0] >= cur: return orig, [], [], len(S)
        rev.add(best[1]); cur = best[0]
    t = render(); pr, ex = check(orig, t)
    return t, pr, ex, len(rev)


def plain_problem(p):
    if p["category"] == "protected term":
        return "protected term \"%s\" appears %d time(s) in the original but %d in your edit" % (p["term"], p["original"], p["new"])
    return nr._plain_problem(dict(p, paragraph=1))


# ---------------------------------------------------------------- detection
def score_all(text, arts, ctx):
    from .artifacts import strip_citations
    text = strip_citations(text)
    out = {}
    for name, a in arts.items():
        try:
            out[name] = a.score(text, ctx)
        except Exception as e:  # noqa: BLE001 - one broken artifact must not stop the others; recorded
            out[name] = {"distance": 0.0, "findings": [], "error": "%s: %s" % (type(e).__name__, e)}
    return out


def fired(name, a, sc):
    return any(abs(f["z"]) >= a.fire_z for f in sc.get("findings", []))


def select_targets(text, arts, ctx, k=8, per_artifact=2):
    from .artifacts import strip_citations
    text = strip_citations(text)
    props = {}
    for name, a in arts.items():
        try:
            t = a.targets(text, ctx, k=per_artifact)
        except Exception as e:  # noqa: BLE001
            t = []; ctx.setdefault("_errors", []).append("%s targets: %s" % (name, e))
        if t: props[name] = sorted(t, key=lambda x: -x["priority"])
    order = sorted(props, key=lambda n: -props[n][0]["priority"])
    sel, r = [], 0
    while len(sel) < k and any(len(props[n]) > r for n in order):
        for n in order:
            if len(props[n]) > r and len(sel) < k: sel.append(props[n][r])
        r += 1
    for i, t in enumerate(sel): t["id"] = "T%d" % (i + 1)
    return sel


def met_targets(targets, before, after, arts, ctx):
    from .artifacts import strip_citations
    b, a = strip_citations(before), strip_citations(after)
    return [t["id"] for t in targets if arts[t["artifact"]].met(t, b, a, ctx)]


def suite_score(targets, orig, text, arts, ctx):
    """Selection score of a candidate (higher is better). With ctx["selection_weights"] (artifacts/weights.py, fitted on
    held-out human and contrast passages, v2): the weighted, uncapped, SD-scaled artifact distance only.
    Without weights (round-1 behaviour): share of targets met - 0.25 x mean artifact distance capped at 3."""
    met = met_targets(targets, orig, text, arts, ctx)
    sc = score_all(text, arts, ctx)
    if ctx.get("selection_weights"):
        from .artifacts import weights as W
        return W.score({k: v["distance"] for k, v in sc.items()}, ctx["selection_weights"]), met, sc
    dist = sum(min(3.0, s["distance"]) for s in sc.values()) / max(1, len(sc))
    return len(met) / max(1, len(targets)) - 0.25 * dist, met, sc


def coverage(orig_scores, final_scores, targets, arts):
    rows = {}
    for name, a in arts.items():
        o, f = orig_scores.get(name, {}), final_scores.get(name, {})
        rows[name] = {"fired": fired(name, a, o), "targeted": any(t["artifact"] == name for t in targets),
                      "moved": f.get("distance", 0) < o.get("distance", 0) - 1e-9,
                      "distance_before": round(o.get("distance", 0), 3), "distance_after": round(f.get("distance", 0), 3),
                      "error": o.get("error") or f.get("error")}
    return rows


# ---------------------------------------------------------------- prompts
def prefix(document):
    return ("You are editing passages of a research paper so that they read like papers written before 2023 by careful "
            "human authors. For each passage you get a short list of measured targets from a writing-analysis suite of "
            "classical tools (era word lists, TF-IDF keyness, collocations, part-of-speech templates, function-word "
            "profiles, punctuation and sentence openers, grammatical dimensions, sentence rules). Each target says what "
            "was measured, how far the passage is from pre-2023 human papers and in which direction, and, where "
            "available, a sentence that shows the habit (BEFORE) and sentences from pre-2023 human papers that use the "
            "alternative (AFTER). Treat targets as evidence, not commands. Edit only targets whose local context and human "
            "examples show a real problem. Preserve useful irregularity and leave the passage unchanged when no edit is "
            "better. When editing, prefer changes to information order, grammatical subject, evidence placement and "
            "sentence grouping over synonym swaps or added signposting. Never change the content.\n\n" + nr.RULES + "\n" + nr.STRUCTURE_RULES + "\nThe whole paper follows, for context only (do not "
            "rewrite it):\n<<<PAPER>>>\n" + document + "\n<<<END PAPER>>>\n")


def target_lines(targets):
    L = []
    for t in targets:
        L.append("- %s [%s]: %s" % (t["id"], t["artifact"], t["text"]))
        if t.get("before"): L.append("    BEFORE: %s" % t["before"])
        for a in t.get("after") or []: L.append("    AFTER (pre-2023 human paper): %s" % a)
    return "\n".join(L) or "- none"


def suffix(text, targets, protected, marked_idx=None, history=None):
    s = "Targets for this passage (at most 8, strongest first):\n" + target_lines(targets)
    if history: s += "\n\n" + history
    s += ("\n\nTechnical vocabulary of this paper; keep every one of these words exactly where it occurs: " +
          (", ".join(sorted(protected)) or "none") + "\n\n")
    if marked_idx is None:
        return s + "The passage:\n" + text + "\n\n" + FORMAT
    S = _sents(text); k = 0; out = []
    for i, x in enumerate(S):
        if i in marked_idx: k += 1; out.append("[[R%d]] %s [[/R%d]]" % (k, x, k))
        else: out.append(x)
    return (s + "Rewrite ONLY the marked sentences R1 to R%d; the rest is context. Change how each marked sentence is "
            "built (subject, order of information), not only its words.\n\nThe passage, with the sentences to rewrite "
            "marked:\n%s\n\n%s" % (k, " ".join(out), FORMAT_SPAN))


def parse_span(raw, k):
    blk = nr.edited_block(raw or "")
    if not blk: return None
    got = {}
    for line in blk.splitlines():
        m = re.match(r"\s*R(\d+)\s*:\s*(.*?)\s*$", line)
        if m: got[int(m.group(1))] = m.group(2)
    return [got.get(j + 1) or None for j in range(k)] if all(j + 1 in got for j in range(k)) else None


def assemble(text, marked_idx, repl):
    S = _sents(text); out, k = [], 0
    for i, s in enumerate(S):
        if i in marked_idx: out.append(repl[k] or s); k += 1
        else: out.append(s)
    return " ".join(" ".join(out).split())


# ---------------------------------------------------------------- one passage
def rewrite_unit(orig, current, document, arts, ctx, provider, approach="best_of_n", n=4, k=8, marked_idx=None,
                 protected=(), check=None, history=None, repair_candidates=True):
    """orig: the original passage (content reference); current: the text to edit now (the original, or the previous
    round's output in a loop); marked_idx: sentence indices of `current` that may change (span mode) or None."""
    check = check or (lambda a, b: contract(a, b, protected))
    log = {"approach": approach}
    with ctx.get("nlp_lock") or _Null():
        code_text, edits = el.code_edits(current, protected, ctx["nlp"])
    if marked_idx is not None:   # span mode: keep code edits inside marked sentences only
        S0, S1 = _sents(current), _sents(code_text)
        if len(S0) == len(S1): code_text = " ".join(S1[i] if i in marked_idx else S0[i] for i in range(len(S0)))
        else: code_text = current
    pr, _ = check(orig, code_text)
    if pr: log["code_contract_failed"] = pr; code_text, edits = current, []
    log["code_edits"] = edits
    scope = " ".join(_sents(code_text)[i] for i in sorted(marked_idx)) if marked_idx is not None else code_text
    if len(scope.split()) < 30: scope = code_text
    targets = select_targets(scope, arts, ctx, k=k)
    log["targets"] = targets
    if approach == "code":
        return code_text, log
    pre, suf = prefix(document), suffix(code_text, targets, protected, marked_idx, history)
    def one_candidate():
        r = provider(pre, suf)
        if marked_idx is None:
            c = nr.edited_block(r.get("text")) or code_text
        else:
            rp = parse_span(r.get("text"), len(marked_idx))
            c = assemble(code_text, sorted(marked_idx), rp) if rp else code_text
        return c, r
    calls = []
    def repaired(c, calls):
        """Up to nr.REPAIR_ROUNDS repair requests naming the contract failures (for every candidate, so
        best_of_n candidates are not reverted wholesale where one repair would have fixed them)."""
        for _ in range(nr.REPAIR_ROUNDS):
            pr, _ = check(orig, c)
            if not pr: break
            fix = ("Your edit failed an automatic content check. Fix ONLY these failures and return the whole passage again.\n"
                   "Failures:\n" + "\n".join("- " + plain_problem(p) for p in pr) + "\n\nORIGINAL passage (for meaning):\n" + orig +
                   "\n\nYour edit:\n" + c + "\n\n" + FORMAT)
            r2 = provider(pre, fix); calls.append(_c(r2)); c = nr.edited_block(r2.get("text")) or c
            if marked_idx is not None:   # span mode: a repair may not change sentences outside the marked ones
                Sn, Sc = _sents(c), _sents(code_text)
                c = " ".join(Sn[i] if i in marked_idx else Sc[i] for i in range(len(Sc))) if len(Sn) == len(Sc) else c
        return c
    if approach == "code_llm":
        c, r = one_candidate(); calls.append(_c(r))
        c = repaired(c, calls)
        final, pr, ex, rv = revert(orig, c, check)
        s, met, sc = suite_score(targets, current, final, arts, ctx)
        log.update(candidates=[{"text": final, "reply": c, "contract_after": pr, "exemptions": ex, "sentence_reverts": rv, "met": met, "suite_score": s}], chosen=0, calls=calls)
        return final, log
    def cand(_):
        cl = []; c, r = one_candidate(); cl.append(_c(r))
        first = c
        if repair_candidates: c = repaired(c, cl)
        return c, first, cl
    with ThreadPoolExecutor(n) as px:
        raw = list(px.map(cand, range(n)))
    cands = []
    for i, (c, first, cl) in enumerate(raw):
        calls.extend(cl)
        f, pr, ex, rv = revert(orig, c, check)
        s, met, _ = suite_score(targets, current, f, arts, ctx)
        cands.append({"k": i, "text": f, "reply": first, "repaired": c, "repair_calls": len(cl) - 1, "contract_after": pr, "exemptions": ex,
                      "sentence_reverts": rv, "met": met, "suite_score": round(s, 4), "words_changed_reply": changed(current, first)})
    # Route the live best-of-N path through the shared evidence-based selector.
    incumbent_score, incumbent_met, _ = suite_score(targets, current, current, arts, ctx)
    incumbent = {"k": -1, "origin": "incumbent", "text": current, "reply": current,
                 "repaired": current, "repair_calls": 0, "contract_after": check(orig, current)[0],
                 "exemptions": [], "sentence_reverts": 0, "met": incumbent_met,
                 "suite_score": round(incumbent_score, 4), "words_changed_reply": 0.0}
    cands = [incumbent] + cands
    incumbent_record = selector.Candidate(
        text=current, origin="incumbent", contract_ok=True,
        human_reference_distance=-float(incumbent_score))
    generated_records = [selector.Candidate(
        text=c["text"], origin="candidate_%s" % c["k"],
        contract_ok=not c["contract_after"],
        resolved_findings=set(c["met"]), regressed_findings=set(),
        human_reference_distance=-float(c["suite_score"]),
        metadata={"candidate_index": c["k"]}) for c in cands if c["k"] != -1]
    chosen_record, selection = selector.select_candidate(
        incumbent_record, incumbent_record, generated_records,
        {t["id"] for t in targets})
    if chosen_record.origin == "incumbent":
        best = incumbent
    else:
        idx = int(chosen_record.origin.split("_")[-1])
        best = next(c for c in cands if c["k"] == idx)
    log.update(candidates=cands, chosen=best["k"], selection=selection, calls=calls)
    return best["text"], log


def _c(r):
    return {k: r.get(k) for k in ("stop_reason", "input_tokens", "output_tokens", "cache_read", "cache_write", "cost_usd", "error", "text")}


class _Null:
    def __enter__(self): return self
    def __exit__(self, *a): return False
