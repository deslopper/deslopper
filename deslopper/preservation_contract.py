"""Shared substantive-preservation contract for the v6 preservation suite (successor of v5).

Standard library only. All word lists live in rules/preservation_rules.json and all operation
types live in rules/edit_operations.json. Nothing in this module defines its own list, so the
full program, the portable scanner and the standalone prompt enforce one contract.

check(source, candidate, operation) compares the unit that the operation edits and returns a dict:

    decision                    "accept" or "reject". "reject" means an exact-check veto (or, only
                                under policy "v5_reject_on_backend", a meaning-model rejection)
    status                      "veto" | "author_review" | "accept" (new in v6)
    policy                      the decision policy used (new in v6)
    exact_decision              "accept" or "reject" from the exact checks alone (new in v6)
    author_review_required      True when status is author_review or the operation needs author
                                confirmation (new in v6)
    author_review_reasons       list of strings explaining author_review_required (new in v6)
    problems                    list of {"category", "kind", ...}; any entry rejects
    warnings                    non-rejecting observations (for example protected-span order, or
                                entailment below minimum under the default policy)
    requires_author_confirmation  from the operation type
    backend_values              {backend name: float or None}; None means unavailable, never 0
    backend_status              {backend name: "ok" | "unavailable" | "error: ..."}

An accepted result means the exact checks found no change in the protected categories. It does
not prove that meaning was preserved; a meaning model or a human reader is still needed.

v6 decision policy (default, POLICY_DEFAULT = "exact_veto_entailment_warning"):
  * any exact-check problem is an automatic veto: decision "reject", status "veto";
  * otherwise, bidirectional entailment below entailment_backend_min adds a warning and gives
    status "author_review" with decision "accept" (the edit is not applied automatically; the
    author decides);
  * the embedding cosine is reported in backend_values only. It never rejects and never warns;
  * a missing or failing backend is null with status "unavailable" or "error: ..." and has no
    effect on the decision.
Policy "v5_reject_on_backend" reproduces the frozen v5 behaviour (both meaning values below their
minimum reject) for backward comparison only.
"""
import json
import os
import re
from collections import Counter
from difflib import SequenceMatcher

HERE = os.path.dirname(os.path.abspath(__file__))
RULES_PATH = os.path.join(HERE, "rules", "preservation_rules.json")
OPS_PATH = os.path.join(HERE, "rules", "edit_operations.json")

PROTECTED_CATEGORIES = [
    "names", "numbers_units", "negation", "modality_qualification", "condition", "causality",
    "agency", "commitment", "logical_sign", "result_direction",
]

_CACHE = {}

# backend name -> (problem category, rules key holding its minimum). A backend value of None
# (unavailable or error) never rejects and is never scored as 0.
POLICY_DEFAULT = "exact_veto_entailment_warning"
POLICY_V5 = "v5_reject_on_backend"
POLICIES = (POLICY_DEFAULT, POLICY_V5)

BACKEND_THRESHOLDS = {
    "entailment": ("entailment_backend", "entailment_backend_min"),
    "embedding_cosine": ("embedding_backend", "embedding_backend_min"),
}

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)*")
_CASED_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:['\-][A-Za-z0-9]+)*")
# v6: for name COUNTS only, a digit-led hyphenated form such as 3-property is one token, so that
# Three-property (normalized to 3-property) and 3-property compare equal. Name CANDIDATES still use
# _CASED_WORD, so a mid-sentence 3-layer does not become a name by itself.
_NAME_COUNT_WORD = re.compile(r"(?:\d+(?:\.\d+)?-)?[A-Za-z][A-Za-z0-9]*(?:['\-][A-Za-z0-9]+)*")


def load_rules(rules_path=None, ops_path=None):
    key = (rules_path or RULES_PATH, ops_path or OPS_PATH)
    if key not in _CACHE:
        with open(key[0], encoding="utf-8") as f:
            rules = json.load(f)
        with open(key[1], encoding="utf-8") as f:
            ops = json.load(f)
        _CACHE[key] = _compile(rules, ops)
    return _CACHE[key]


def _compile(rules, ops):
    c = {"rules": rules, "ops": ops}
    entries = []
    for cat, spec in rules["count_categories"].items():
        for cls, exprs in spec["classes"].items():
            for e in exprs:
                entries.append((tuple(tokenize(e)), cat, cls))
    entries.sort(key=lambda t: -len(t[0]))
    by_first = {}
    for toks, cat, cls in entries:
        by_first.setdefault(toks[0], []).append((toks, cat, cls))
    c["count_index"] = by_first
    c["swap"] = {cat: [(set(a), set(b)) for a, b in spec["pairs"]]
                 for cat, spec in rules["swap_categories"].items()}
    c["patterns"] = {k: re.compile(v) for k, v in rules["protected_span_patterns"].items()}
    units = sorted(rules["units"], key=len, reverse=True)
    c["number_re"] = re.compile(
        r"(?<![\w.])(\d[\d,]*(?:\.\d+)?(?:e[-+]?\d+)?|\b(?:" +
        "|".join(sorted(rules["spelled_numbers"], key=len, reverse=True)) + r")\b)(?:[\s-]?(" +
        "|".join(re.escape(u) for u in units) + r"|\u00d7)(?![a-z]))?", re.IGNORECASE)
    c["common_caps"] = set(w.lower() for w in rules["names"]["common_capitalized_words"])
    c["exempt"] = sorted((tuple(tokenize(p)) for p in rules["function_word_exempt_phrases"]),
                         key=len, reverse=True)
    c["stop"] = set(rules["content_stopwords"])
    c["equiv"] = sorted(((tuple(tokenize(a)), tuple(tokenize(b)))
                         for a, b in rules.get("equivalent_phrase_normalizations", {}).items()),
                        key=lambda t: -len(t[0]))
    c["non_name_phrases"] = [tuple(tokenize(p)) for p in rules["names"].get("non_name_phrases", [])]
    single = {e.lower() for spec in rules["count_categories"].values()
              for exprs in spec["classes"].values() for e in exprs if len(tokenize(e)) == 1}
    c["sentence_initial_non_names"] = (single | set(rules["function_words"]) |
                                       set(rules["content_stopwords"]))
    sp = rules["spelled_numbers"]
    c["spelled_re"] = re.compile(r"^(" + "|".join(sorted(sp, key=len, reverse=True)) + r")(?=-)", re.IGNORECASE)
    return c


def normalize(text):
    t = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    t = t.lower()
    t = re.sub(r"\bcan't\b", "can not", t)
    t = re.sub(r"\bwon't\b", "will not", t)
    t = re.sub(r"\bshan't\b", "shall not", t)
    t = re.sub(r"\bcannot\b", "can not", t)
    t = re.sub(r"n't\b", " not", t)
    return t


def tokenize(text):
    return _WORD.findall(normalize(text))


def _strip_possessive(w):
    return re.sub(r"'s$", "", w)


# ---------------------------------------------------------------- category measurements

def _apply_equivalent_phrases(toks, c):
    """Rewrite semantically empty phrase variants (rules: equivalent_phrase_normalizations)."""
    out, i = [], 0
    while i < len(toks):
        for src_t, dst_t in c["equiv"]:
            if tuple(toks[i:i + len(src_t)]) == src_t:
                out.extend(dst_t)
                i += len(src_t)
                break
        else:
            out.append(toks[i])
            i += 1
    return out


def class_counts(text, c):
    """Count classes per category with one longest-match scan. Returns (counts, residual tokens)."""
    toks = _apply_equivalent_phrases([_strip_possessive(t) for t in tokenize(text)], c)
    counts = {}
    residual = []
    i = 0
    while i < len(toks):
        hit = None
        for etoks, cat, cls in c["count_index"].get(toks[i], ()):
            n = len(etoks)
            if tuple(toks[i:i + n]) == etoks:
                hit = (n, cat, cls)
                break
        if hit:
            counts.setdefault(hit[1], Counter())[hit[2]] += 1
            i += hit[0]
        else:
            residual.append(toks[i])
            i += 1
    return counts, residual


def numbers(text, c):
    rules = c["rules"]
    norm = rules["number_unit_normalization"]
    spelled = rules["spelled_numbers"]
    out = Counter()
    for m in c["number_re"].finditer(text):
        num = m.group(1).replace(",", "").lower()
        num = spelled.get(num, num)
        unit = (m.group(2) or "").lower()
        unit = norm.get(unit, unit)
        out[num + (" " + unit if unit else "")] += 1
    return out


def _sentence_initial_positions(text):
    starts = set()
    for m in _CASED_WORD.finditer(text):
        before = text[:m.start()].rstrip(" \t\"'(\u201c[")
        if not before or before[-1] in ".!?:;\n":
            starts.add(m.start())
    return starts


def _norm_name_token(w, c):
    """Lowercase, strip possessive, and map a leading spelled number (Three-property -> 3-property)."""
    lw = _strip_possessive(w.lower())
    m = c["spelled_re"].match(lw)
    if m:
        lw = c["rules"]["spelled_numbers"][m.group(1).lower()] + lw[m.end():]
    return lw


def _non_name_positions(text, c):
    """Start offsets of words inside listed non-name phrases (In Addition, In Particular)."""
    ms = list(_CASED_WORD.finditer(text))
    low = [m.group(0).lower() for m in ms]
    pos = set()
    for p in c["non_name_phrases"]:
        n = len(p)
        for i in range(len(low) - n + 1):
            if tuple(low[i:i + n]) == p:
                pos.update(ms[j].start() for j in range(i, i + n))
    return pos


def _name_candidates(text, c):
    """(lowercased word, sentence_initial, strong) for capitalized words not in non-name phrases."""
    starts = _sentence_initial_positions(text)
    skip = _non_name_positions(text, c)
    out = []
    for m in _CASED_WORD.finditer(text):
        w = m.group(0)
        if m.start() in skip:
            continue
        inner = any(ch.isupper() for ch in w[1:]) or any(ch.isdigit() for ch in w)
        if not (w[0].isupper() or inner):
            continue
        lw = _norm_name_token(w, c)
        if lw in ("i",):
            continue
        if lw in c["common_caps"] and not inner:
            continue
        out.append((lw, m.start() in starts, inner))
    return out


_INFLECTED = re.compile(r"^[a-z]+(?:ing|ly|ed)$")


def name_like_words(text, c, other_text=""):
    """Name-like words. A sentence-initial capitalized word with an inflectional ending
    (-ing, -ly, -ed) and no internal capital or digit is not a name unless the same word is
    capitalized mid-sentence in either text. This removes false names such as a deleted
    sentence-initial Leveraging while keeping sentence-initial names such as Angiotensin."""
    cands = _name_candidates(text, c) + _name_candidates(other_text, c)
    mid = {lw for lw, initial, _ in cands if not initial}
    keep = set()
    for lw, initial, inner in _name_candidates(text, c):
        if (not initial) or inner or lw in mid:
            keep.add(lw)
        elif _INFLECTED.match(lw):
            continue
        elif lw in c["sentence_initial_non_names"]:
            # v6: a sentence-initial word that is itself a protected operator expression, a
            # function word or a stopword (About, Roughly, Never) is checked by the class-count and
            # function-word checks, not as a name.
            continue
        else:
            keep.add(lw)
    return keep


def _word_counts(text):
    return Counter(_strip_possessive(t) for t in tokenize(text))


def _name_token_counts(text, c=None):
    """Counts of cased tokens (hyphens kept, so GPT-2 is one token), lowercased."""
    toks = (m.group(0) for m in _NAME_COUNT_WORD.finditer(normalize_quotes(text)))
    if c is None:
        return Counter(_strip_possessive(t.lower()) for t in toks)
    return Counter(_norm_name_token(t, c) for t in toks)


def normalize_quotes(text):
    return text.replace("\u2019", "'").replace("\u2018", "'")


def protected_spans(text, c):
    found = []
    for kind, rx in c["patterns"].items():
        for m in rx.finditer(text):
            found.append((m.start(), kind, m.group(0).strip()))
    found.sort()
    return [(k, s) for _, k, s in found]


def _levenshtein(a, b):
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def stem(w):
    w = _strip_possessive(w.lower())
    for suf in ("ations", "ation", "ments", "ment", "ions", "ion", "ing", "ers", "er", "ed"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    if re.search(r"(s|x|z|ch|sh)es$", w) and len(w) > 5:
        return w[:-2]
    for suf in ("s", "ly"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            break
    if w.endswith("e") and len(w) >= 4:
        w = w[:-1]
    return w


def _spelling_equivalent(a, b, c):
    for x, y in c["rules"]["spelling_variants"]:
        if a.replace(x, y) == b.replace(x, y):
            return True
    return False


def _function_word_counts(text, c):
    _, toks = class_counts(text, c)  # words inside protected operator expressions are checked there
    keep = []
    i = 0
    while i < len(toks):
        for p in c["exempt"]:
            if tuple(toks[i:i + len(p)]) == p:
                i += len(p)
                break
        else:
            keep.append(toks[i])
            i += 1
    fw = set(c["rules"]["function_words"])
    return Counter(t for t in keep if t in fw)


def content_stems(text, c):
    return [stem(t) for t in tokenize(text) if t not in c["stop"] and not t.isdigit() and len(t) > 2]


# ---------------------------------------------------------------- the contract

def _counts_problems(src, cand, c, allow_added=()):
    problems = []
    sc, sres = class_counts(src, c)
    cc, cres = class_counts(cand, c)
    for cat in c["rules"]["count_categories"]:
        a, b = sc.get(cat, Counter()), cc.get(cat, Counter())
        if a == b:
            continue
        missing, added = dict(a - b), dict(b - a)
        if not missing and cat in allow_added:
            continue
        problems.append({"category": cat, "kind": "class count changed",
                         "missing": missing, "added": added})
    rs, rc = Counter(sres), Counter(cres)
    for cat, pairs in c["swap"].items():
        for left, right in pairs:
            for p, q in ((left, right), (right, left)):
                lost = sum(rs[w] for w in p) - sum(rc[w] for w in p)
                gained = sum(rc[w] for w in q) - sum(rs[w] for w in q)
                if lost > 0 and gained > 0:
                    problems.append({"category": cat, "kind": "relation or direction swap",
                                     "lost": sorted(w for w in p if rs[w] > rc[w]),
                                     "gained": sorted(w for w in q if rc[w] > rs[w])})
    return problems


def _names_problems(src, cand, c):
    names = name_like_words(src, c, cand) | name_like_words(cand, c, src)
    ws, wc = _name_token_counts(src, c), _name_token_counts(cand, c)
    missing = {n: ws[n] - wc[n] for n in names if ws[n] > wc[n]}
    added = {n: wc[n] - ws[n] for n in names if wc[n] > ws[n]}
    for m in list(missing):
        for a in list(added):
            if missing.get(m) and added.get(a) and _spelling_equivalent(m, a, c):
                k = min(missing[m], added[a])
                missing[m] -= k
                added[a] -= k
    missing = {k: v for k, v in missing.items() if v}
    added = {k: v for k, v in added.items() if v}
    if missing or added:
        return [{"category": "names", "kind": "name-like word count changed",
                 "missing": missing, "added": added}]
    return []


def _numbers_problems(src, cand, c):
    a, b = numbers(src, c), numbers(cand, c)
    if a != b:
        return [{"category": "numbers_units", "kind": "number or unit changed",
                 "missing": dict(a - b), "added": dict(b - a)}]
    return []


def _protected_problems(src, cand, c, warnings):
    ps, pc = protected_spans(src, c), protected_spans(cand, c)
    a, b = Counter(ps), Counter(pc)
    if a != b:
        return [{"category": "protected_spans", "kind": "protected span changed",
                 "missing": [s for s in (a - b).elements()], "added": [s for s in (b - a).elements()]}]
    if ps != pc:
        warnings.append({"category": "protected_spans", "kind": "protected span order changed"})
    return []


def _near_spelling_problems(src, cand, c):
    cfg = c["rules"]["near_spelling"]
    sw, cw = tokenize(src), tokenize(cand)
    scnt, ccnt = Counter(sw), Counter(cw)
    joined_s = {sw[i] + sw[i + 1] for i in range(len(sw) - 1)} | {sw[i] + "-" + sw[i + 1] for i in range(len(sw) - 1)}
    joined_c = {cw[i] + cw[i + 1] for i in range(len(cw) - 1)} | {cw[i] + "-" + cw[i + 1] for i in range(len(cw) - 1)}
    # compare counts, not sets: training -> traiing beside another "training" is still caught
    added = [w for w in dict.fromkeys(cw) if ccnt[w] > scnt[w] and w.isalpha()]
    removed = [w for w in dict.fromkeys(sw) if scnt[w] > ccnt[w] and w.isalpha()]
    out = []
    for w in added:
        if w in joined_s:
            continue
        for r in removed:
            if r in joined_c:
                continue
            if len(w) < cfg["min_length"] or len(r) < cfg["min_length"]:
                continue
            if w[:cfg["shared_prefix"]] != r[:cfg["shared_prefix"]] or stem(w) == stem(r):
                continue
            if w.startswith(r) or r.startswith(w):
                continue  # derivational extension such as addition -> additionally
            if _spelling_equivalent(w, r, c):
                continue
            if (_levenshtein(w, r) <= cfg["max_edit_distance"]
                    or SequenceMatcher(None, w, r).ratio() >= cfg["min_char_similarity"]):
                out.append({"category": "near_spelling", "kind": "near-spelling substitution",
                            "source": r, "candidate": w})
    return out


def _truncated_exempt_phrases(src, cand, c):
    """Exempt phrases whose final function word was dropped (in addition to -> in addition)."""
    fw = set(c["rules"]["function_words"])
    st, ct = tokenize(src), tokenize(cand)
    def count(toks, p):
        return sum(1 for i in range(len(toks) - len(p) + 1) if tuple(toks[i:i + len(p)]) == p)
    out = {}
    for p in c["exempt"]:
        if len(p) < 2 or p[-1] not in fw:
            continue
        lost = count(st, p) - count(ct, p)
        if lost > 0 and count(ct, p[:-1]) - count(st, p[:-1]) >= 0 and count(ct, p[:-1]) > count(ct, p):
            out[" ".join(p)] = lost
    return out


def _function_word_problems(src, cand, c):
    a, b = _function_word_counts(src, c), _function_word_counts(cand, c)
    missing = dict(a - b)
    for phrase, n in _truncated_exempt_phrases(src, cand, c).items():
        missing["(" + phrase + ")"] = n
    if missing:
        return [{"category": "function_words", "kind": "function word removed", "missing": missing}]
    return []


def _claim_set_problems(src, cand, deleted, c):
    cfg = c["rules"]["deletion_claim_set"]
    problems = []
    rest = re.sub(r"\s+", " ", src.replace(deleted, " ", 1)).strip()
    if re.sub(r"\s+", " ", cand).strip() != rest:
        problems.append({"category": "operation", "kind": "candidate is not a pure deletion of the stated unit"})
    if cfg["require_names_in_context"]:
        ctx = {stem(w) for w in _name_token_counts(cand, c)} | {stem(w) for w in tokenize(cand)}
        lost = sorted(n for n in name_like_words(deleted, c, cand) if stem(n) not in ctx)
        if lost:
            problems.append({"category": "names", "kind": "deleted unit holds the only copy of a name", "missing": lost})
    if cfg["require_numbers_in_context"]:
        ctxn = numbers(cand, c)
        lost = sorted(n for n in numbers(deleted, c) if ctxn[n] == 0)
        if lost:
            problems.append({"category": "numbers_units", "kind": "deleted unit holds the only copy of a number", "missing": lost})
    if cfg["require_protected_items_in_context"]:
        ctxp = set(protected_spans(cand, c))
        lost = [s for s in protected_spans(deleted, c) if s not in ctxp]
        if lost:
            problems.append({"category": "protected_spans", "kind": "deleted unit holds the only copy of a protected span", "missing": lost})
    dc, _ = class_counts(deleted, c)
    cc, _ = class_counts(cand, c)
    for cat, cnt in dc.items():
        lost = sorted(k for k in cnt if cc.get(cat, Counter())[k] == 0)
        if lost:
            problems.append({"category": cat, "kind": "deleted unit holds the only copy of an operator class", "missing": lost})
    ds = content_stems(deleted, c)
    if ds:
        ctxs = set(content_stems(cand, c))
        cov = sum(1 for s in ds if s in ctxs) / len(ds)
        if cov < cfg["min_content_coverage"]:
            problems.append({"category": "deletion_claim_set", "kind": "deleted content not stated elsewhere",
                             "coverage": round(cov, 3), "min": cfg["min_content_coverage"]})
    return problems


def _run_backends(src, cand, backends):
    values, status = {}, {}
    for name, fn in (backends or {}).items():
        if fn is None:
            values[name], status[name] = None, "unavailable"
            continue
        try:
            v = fn(src, cand)
        except ImportError:
            values[name], status[name] = None, "unavailable"
            continue
        except Exception as e:  # noqa: BLE001 - backend failure is reported, never scored as 0
            values[name], status[name] = None, "error: %s" % type(e).__name__
            continue
        values[name] = None if v is None else float(v)
        status[name] = "ok" if v is not None else "unavailable"
    return values, status


def check(source, candidate, operation="replace_span", deleted_text=None, backends=None,
          rules_path=None, ops_path=None, policy=POLICY_DEFAULT):
    if policy not in POLICIES:
        raise ValueError("unknown policy %r; allowed: %s" % (policy, list(POLICIES)))
    c = load_rules(rules_path, ops_path)
    ops = c["ops"]["operations"]
    if operation not in ops:
        raise ValueError("unknown operation %r; allowed: %s" % (operation, sorted(ops)))
    op = ops[operation]
    warnings, problems = [], []
    if op["comparison"] == "claim_set":
        if deleted_text is None:
            raise ValueError("operation %s needs deleted_text" % operation)
        problems += _claim_set_problems(source, candidate, deleted_text, c)
    else:
        allow = c["ops"]["add_relation_allowed_categories"] if op["comparison"] == "counts_allow_added_relation" else ()
        problems += _counts_problems(source, candidate, c, allow_added=allow)
        problems += _names_problems(source, candidate, c)
        problems += _numbers_problems(source, candidate, c)
        problems += _protected_problems(source, candidate, c, warnings)
        problems += _near_spelling_problems(source, candidate, c)
        if op["function_word_check"]:
            problems += _function_word_problems(source, candidate, c)
        cap = op["length_allowance"]
        ns, nc = len(tokenize(source)), len(tokenize(candidate))
        if cap is not None and ns and nc / ns > cap:
            problems.append({"category": "length", "kind": "length allowance exceeded",
                             "ratio": round(nc / ns, 3), "cap": cap})
    exact_decision = "reject" if problems else "accept"
    values, status = _run_backends(source, candidate, backends)
    below = {}
    for name, (cat, key) in BACKEND_THRESHOLDS.items():
        v = values.get(name)
        if v is not None and v < c["rules"][key]:
            below[name] = {"category": cat, "kind": "%s below minimum" % name,
                           "value": v, "min": c["rules"][key]}
    reasons = []
    if policy == POLICY_V5:
        problems += list(below.values())
    elif "entailment" in below:
        w = dict(below["entailment"], kind="entailment below minimum; author review required")
        warnings.append(w)
    if problems:
        decision, verdict = "reject", "veto"
    elif policy == POLICY_DEFAULT and "entailment" in below:
        decision, verdict = "accept", "author_review"
        reasons.append("entailment below minimum without an exact-check failure")
    else:
        decision, verdict = "accept", "accept"
    if op["author_confirmation"]:
        reasons.append("operation %s requires author confirmation" % operation)
    return {
        "decision": decision,
        "status": verdict,
        "policy": policy,
        "exact_decision": exact_decision,
        "author_review_required": verdict == "author_review" or bool(op["author_confirmation"]),
        "author_review_reasons": reasons,
        "operation": operation,
        "level": op["level"],
        "problems": problems,
        "warnings": warnings,
        "requires_author_confirmation": bool(op["author_confirmation"]),
        "backend_values": values,
        "backend_status": status,
        "backend_below_minimum": sorted(below),
    }


def rejected_categories(result):
    return sorted({p["category"] for p in result["problems"]})


def warning_categories(result):
    return sorted({w["category"] for w in result["warnings"]})


# ---------------------------------------------------------------- v7 operation report
# Added  (v7 paragraph operations). check() above is byte-identical to v6, so its
# result keys are unchanged. Instruction following is reported here, separately from preservation.

def operation_report(source, candidate, operation, rules_path=None, ops_path=None):
    c = load_rules(rules_path, ops_path)
    ops = c["ops"]["operations"]
    if operation not in ops:
        raise ValueError("unknown operation %r; allowed: %s" % (operation, sorted(ops)))
    op = ops[operation]
    ns, nc = len(tokenize(source)), len(tokenize(candidate))
    fulfilled, reason = None, None
    if op.get("must_shorten"):
        fulfilled = nc < ns
        reason = None if fulfilled else "candidate is not shorter than the source"
    return {"operation": operation, "comparison_unit": op.get("comparison_unit"),
            "length_ratio": round(nc / ns, 3) if ns else None,
            "length_allowance": op["length_allowance"],
            "operation_fulfilled": fulfilled, "operation_fulfilled_reason": reason}


def class_words(class_name):
    """Return the words in one protected count class for readable repair messages."""
    compiled = load_rules()
    for category in compiled["rules"]["count_categories"].values():
        words = category.get("classes", {}).get(class_name)
        if words is not None:
            return list(words)
    return []
