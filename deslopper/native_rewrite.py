"""Whole-passage rewriting that uses the suite as designed.

Two modes share one pipeline.

native
    Run `check` (engine v7 sentence diagnoses, which include the self-sabotage screen) and
    `structure` (redundancy, relation graph, claims without evidence, density) on the whole
    passage. Send every finding, sentence-level and document-level, together with the whole
    passage, in one request, and ask for a rewritten passage.

strengthened
    Everything in native, plus: the quick scan (response residue, house style, caveat placement,
    stacked hedges, the 54-entry section G screen, over-flag terms), every bundled forensic word
    list (slop-term tiers, machine-distinctive unigrams, bigrams, trigrams and adjectives, the
    subject-controlled lists; the assistant-chat lists are not shipped in the public build), and every engine v7
    measurement compared with a human reference for the passage's kind of text. Every
    measurement that deviates toward model text becomes an edit target, grouped by capability
    family, with no cap on the count. After the rewrite the targeted measurements are measured
    again, and one more round is run on the targets that did not move.

Both modes then run the preservation contract (operation `rewrite_paragraph`, per paragraph).
If the contract fails, the specific failures are sent back for one repair round. If it still
fails, only the offending sentences of the failing paragraph are reverted to the original; a
paragraph is reverted whole only when no sentence-level revert passes.

The model may split and merge sentences, reorder clauses within a paragraph, remove long dashes
and colon chains, and replace stock phrasing. It must keep every claim, number, name, citation,
negation, qualifier and the paragraph order.

The provider is any callable provider(prompt, max_tokens) -> {"text", "stop_reason", ...} or
{"error"}. Nothing here calls a network service by itself.
"""

import csv
import io
import json
import math
import os
import re

from . import preservation_contract as pc

HERE = os.path.dirname(os.path.abspath(__file__))
WL = os.path.join(HERE, "data", "word_lists")
EDIT_OPERATION = "rewrite_paragraph"
START, END = "<<<EDITED>>>", "<<<END>>>"

RULES = """Allowed operations (use them wherever a finding calls for them):
- split a sentence that carries several argumentative moves; merge closely related short sentences
  within one paragraph;
- move a clause within its paragraph, or reorder clauses inside a sentence;
- remove long dashes, colon chains and semicolon chains by rewriting the sentence;
- delete or replace stock phrasing, wrappers, promotional and dramatic framing;
- use "we" for the authors' own choices and analyses where the passage is written by authors;
- delete a sentence only when it restates another sentence of the passage and carries nothing new.

Hard constraints (an edit that breaks one is rejected):
- keep every claim, result, number, unit, name, citation, equation, symbol, URL, code span and
  quoted string, written exactly as in the input;
- keep every negation (not, no, never, without), every modal and hedge (may, might, can, could,
  likely), every quantifier (all, only, at least, most), every condition (if, unless, when), every
  causal or contrast relation, and the direction of every comparison;
- keep every qualification and limitation, and keep the paragraphs in their original order (the
  same number of paragraphs);
- do not add a claim, a specific, a name, a number, an example or a motivation that is not in the
  input. When a fix would need new information, restructure without it or leave that span as it is;
- the edited passage may be at most 1.3 times as long as the input, paragraph by paragraph.

Bounded edits that are allowed because they need no new information:
- move or copy a term's definition from later in the paper (its own words) to the term's first use;
- lower-case common words capitalized as if they were names (not defined method or dataset names);
- delete leftover assistant placeholder text or notes to the author;
- add an explicit connective only where the relation is already stated or implied by the adjacent sentences.
Numbers, names, citations, claims, every "we/our/us" and every "will" stay protected.

Edits that the automatic check rejects most often, and must not be made:
- turning "we", "our" or "us" into a passive or an impersonal subject ("We provide evidence" -> "Evidence is
  provided"): keep every we/our/us; prefer active voice with "we" for the authors' own actions;
- dropping a clause, a participial tail or a term while splitting or shortening a sentence: when you split
  "A, suppressing B and thereby C", every part (A, B, C and the relation word) must appear in the new sentences;
- changing a future commitment ("we will release") or a tense that carries a claim;
- writing a new sentence that states something the input does not state, or replacing a fragment by a claim.

How to split without losing meaning (an automatic check counts these words): when you split or reorder, keep every
relation word of the input in one of the new sentences (because, so, since, therefore, though, although, while, if,
unless, only, not, may, can). For example "A, because B" becomes "A. This is because B", not "A. B". Do not add
words of these kinds that the input lacks, and do not add verbs of evidence (show, demonstrate, prove, reveal) or
number words (one, two, single) that the input lacks.
"""

OUTPUT = """Address every finding listed above. A finding is addressed by an edit, not by a comment; leave a finding
unaddressed only when every possible edit would need new information or change the meaning, and then name it under
CHANGES with that reason. Return exactly this:
<<<EDITED>>>
<the complete edited passage, paragraphs separated by blank lines>
<<<END>>>
CHANGES:
- <one line per change: finding addressed, and what changed>
"""


# ---------------------------------------------------------------- text helpers

_DASH_IN_WORD = re.compile(r"(?<=\w)[\u2010\u2011\u2012\u2013\u2014](?=\w)")


def _check(source, candidate, **kw):
    """The preservation contract, unchanged, applied after typographic normalization (_norm_typo): a dash of any
    kind between two word characters (Navier\u2013Stokes) is compared as a hyphen (Navier-Stokes), and curly
    quotes as straight quotes. Without it the contract reads house-style fixes the suite itself recommends as
    changed names or changed protected spans."""
    return pc.check(_norm_typo(source), _norm_typo(candidate), **kw)


_QUOTES = str.maketrans({"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'"})


def _norm_typo(t):
    """Typographic normalization before the contract: a dash between word
    characters becomes a hyphen, and curly quotes become straight quotes. Both are house-style fixes the suite asks
    for; without this the contract read straightened quotes around a quoted phrase as a changed protected span."""
    return _DASH_IN_WORD.sub("-", t).translate(_QUOTES)

# ---------------------------------------------------------------- structure and contract additions
# Observed on earlier strengthened rewrites:
# (1) a rewrite deleted two whole sentences and the contract accepted it, because the contract counts protected word
#     classes and those sentences held none; (2) the sentence-level revert could not restore a source sentence that had
#     no rewritten counterpart left; (3) the final passages changed about 5 percent of words because one repair round
#     left most failing paragraphs to the revert step (864 sentences reverted over 30 papers); (4) rewrites kept the
#     rhetorical frame and made sentence lengths more uniform. The contract itself (preservation_contract.py) is
#     unchanged; the deletion check is added on top of it.

_STOP = set("""about above after again against also among because been before being below between both could does
doing down during each from further have having here into itself just more most must only other over same should since
some such than that their them then there these they this those through under until very were what when where which
while will with within without would your thus hence therefore however moreover furthermore additionally specifically
used using uses""".split())
DELETION_MIN_WORDS = 4      # a source sentence with fewer distinct content words is not checked
DELETION_MAX_RECALL = 0.5   # flagged when under half of its content words appear anywhere in the edited paragraph


def _content_keys(s):
    """Content words of a sentence (four letters or more, not function words), cut to their first five letters so that
    ordinary inflection and derivation (emphasizes / emphasis, sample / sampling) still match."""
    return {w[:5] for w in (x.lower() for x in re.findall(r"[A-Za-z][A-Za-z\-]{3,}", s)) if w not in _STOP}


def deleted_sentence_problems(source_par, cand_par):
    """Source sentences whose content is missing from the edited paragraph. A sentence counts as deleted when
    fewer than half of its content words appear anywhere in the edited paragraph. A deleted restatement whose words
    remain in the paragraph is not flagged (restatements may be deleted)."""
    ck = _content_keys(cand_par); out = []
    for s in sentences(source_par):
        ks = _content_keys(s)
        if len(ks) < DELETION_MIN_WORDS:
            continue
        rec = sum(k in ck for k in ks) / len(ks)
        if rec < DELETION_MAX_RECALL:
            out.append({"category": "deleted sentence", "kind": "source sentence content missing", "sentence": s[:400],
                        "content_recall": round(rec, 2)})
    return out


_COND = re.compile(r"\b(when|whenever|if|unless)\b(?P<cond>.+?)\b(but|yet|while|whereas)\b(?P<rest>.+)", re.I)


def condition_split_problems(source_par, cand_par):
    """A source sentence of the form "... when/if/unless A but/yet/while B ..." states one condition
    made of both A and B. Flag an edit whose sentence carrying the condition word and most of A's content words no longer
    carries most of B's content words (the condition was split, so A alone reads as the condition). Found by reading
    the loop outputs: "occurs when the dynamics are unchanged but the frame differs" became "occurs when the dynamics are
    unchanged. The frame, however, differs", which the counting contract cannot see. A reworded condition (no edited
    sentence holds the condition word with half of A's content words) is not checked."""
    out = []
    cands = sentences(cand_par)
    for s in sentences(source_par):
        m = _COND.search(s)
        if not m: continue
        a, b = _content_keys(m.group("cond")), sorted(_content_keys(m.group("rest")))[:4]
        if len(a) < 2 or len(b) < 2: continue
        word = m.group(1).lower(); best = None
        for c in cands:
            if not re.search(r"\b%s\b" % word, c, re.I): continue
            ck = _content_keys(c); r = sum(k in ck for k in a) / len(a)
            if r >= 0.5 and (best is None or r > best[0]): best = (r, ck)
        if best is None: continue
        keep = sum(k in best[1] for k in b) / len(b)
        if keep < 0.5:
            out.append({"category": "condition split", "kind": "a '%s ... %s ...' condition was split across sentences" % (word, m.group(3).lower()),
                        "sentence": s[:400], "second_part_recall": round(keep, 2)})
    return out


_NEG = re.compile(r"\b(no|not|never|none|nothing|neither|nor|cannot|without)\b|n't\b", re.I)
_PUNCT_CONTRAST = re.compile(r"\b(but|yet|however|whereas|while|instead|although|though|in contrast|nevertheless|still)\b|;", re.I)


def punctuation_contrast_problems(source_par, cand_par):
    """A source sentence "X; Y" whose two clauses have opposite polarity (one
    negated, the other not) carries a contrast in its punctuation alone ("no procedure reaches it; a curriculum does").
    Flag an edit that puts both clauses in one sentence without a semicolon or a contrast word, so the second clause
    falls under the first one's scope ("no procedure reaches it, and a curriculum does so"). Found by reading the
    scaled study's round 1; the counting contract sees no contrast word to count."""
    out = []
    cands = sentences(cand_par)
    for s in sentences(source_par):
        for sep in (";",):   # colons removed: on the loop outputs they introduced elaborations, not contrasts (2 false flags)
            if sep not in s: continue
            left, right = s.split(sep, 1)
            if bool(_NEG.search(left)) == bool(_NEG.search(right)): continue
            L, Rk = _content_keys(left), _content_keys(right)
            if len(L) < 2 or len(Rk) < 2: continue
            for c in cands:
                ck = _content_keys(c)
                if sum(k in ck for k in L) / len(L) >= 0.5 and sum(k in ck for k in Rk) / len(Rk) >= 0.5:
                    if not _PUNCT_CONTRAST.search(c) and sep not in c:
                        out.append({"category": "contrast lost", "kind": "a '%s' between a negated and a positive clause became a plain join" % sep,
                                    "sentence": s[:400]})
                    break
    return out


def paragraph_problems(source_par, cand_par):
    """The contract's problems for one paragraph plus the deleted-sentence check and the condition and
    punctuation-contrast checks."""
    return (_check(source_par, cand_par, operation=EDIT_OPERATION, backends=None)["problems"]
            + deleted_sentence_problems(_norm_typo(source_par), _norm_typo(cand_par))
            + condition_split_problems(_norm_typo(source_par), _norm_typo(cand_par))
            + punctuation_contrast_problems(_norm_typo(source_par), _norm_typo(cand_par)))


FRAME_PATTERNS = [
    (r"^(together|taken together|collectively|overall|in summary|in short|in sum)\b", "wrap-up opening"),
    (r"^(these|this|such|both) (findings|results|observations|studies|experiments|analyses|properties|components|"
     r"choices|design|distinction|separation|decomposition|framework|approach|setup|gap|limitation)s?\b", "summary-pointer opening"),
    (r"\b(two|three|four|five)fold\b|\bcontributions are\b", "enumerated scaffold"),
    (r"^(first|second|third|fourth|finally|lastly)\b,?", "enumerated scaffold"),
    (r"^(moreover|furthermore|additionally|in addition|importantly|notably|crucially|specifically|in particular|"
     r"in turn|to this end|motivated by|to address this|by contrast|in contrast|conversely|thus|therefore|hence|"
     r"consequently|accordingly|as a result)\b", "formulaic transition opening"),
    (r"^there (is|are|remains?)\b", "existential opening"),
    (r"\baddresses (this|these|the) (failure mode|gap|limitation|challenge|problem|issue)s?\b", "announcement frame"),
]


def frame_hits(sentence):
    w = sentence.strip().lower()
    return [name for pat, name in FRAME_PATTERNS if re.search(pat, w)]


def _lengths(par):
    return [len(x.split()) for x in sentences(par)]


def _sd(xs):
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5


def structure_followups(src_pars, cur_pars, first=0):
    """Measured structure items for the second round, per paragraph: sentence lengths that became more
    uniform than in the original, stock frames and formulaic openings still present, and sentences left verbatim."""
    items = []
    for k, (a, b) in enumerate(zip(src_pars, cur_pars)):
        la, lb = _lengths(a), _lengths(b)
        if len(la) >= 4 and _sd(lb) < 0.9 * _sd(la):
            items.append("paragraph %d: sentence lengths became more uniform than in the original (spread %.0f words, "
                         "original %.0f). Vary them: keep or rebuild one long sentence, join two short ones, or let a "
                         "short plain sentence stand." % (first + k + 1, _sd(lb), _sd(la)))
        for x in sentences(b):
            h = frame_hits(x)
            if h:
                items.append("paragraph %d, sentence beginning \"%s\": %s. Reword it without the frame, keeping its "
                             "content and any relation word inside the sentence." % (
                                 first + k + 1, " ".join(x.split()[:8]), ", ".join(sorted(set(h)))))
        S = set(sentences(a)); kept = [x for x in sentences(b) if x in S]
        if len(la) >= 3 and len(kept) * 2 > len(lb):
            items.append("paragraph %d: %d of %d sentences are unchanged from the original. Reword the ones that carry "
                         "a finding or a frame (change how the sentence is built, not only its punctuation)." % (
                             first + k + 1, len(kept), len(lb)))
    return items


STRUCTURE_RULES = """Sentence and paragraph structure. Earlier rewrites changed punctuation while preserving stock rhetorical frames and making sentence lengths more uniform:
- Reword, do not only re-punctuate. For each sentence you edit, change how it is built: a different grammatical
  subject, a different order of information, a clause turned into its own sentence, or a short sentence folded into
  its neighbour. Replacing a colon or semicolon with a period, or adding "that" or "which", does not by itself address
  a finding.
- Remove stock frames and keep what they carry: enumerated scaffolds ("Our contributions are threefold. First, ...
  Second, ..."), wrap-up sentences ("Together, these findings show ...", "These results establish ..."), and
  announcement sentences ("X addresses this failure mode by ...", "Motivated by this, we propose ..."). State the
  content directly or fold it into the sentence that gives the evidence. Every claim a frame states must remain.
- Vary sentence length. Keep a long sentence when it holds one line of argument; join two short sentences that make
  one point; let a short plain sentence stand next to a long one. Do not cut every long sentence into equal medium
  ones: in a paragraph of four or more sentences, the spread of sentence lengths should stay at least as large as in
  the original.
- Do not add sentence openings such as "This/These ...", "Moreover", "Furthermore", "Additionally", "Specifically",
  "In turn", "Thus", "Therefore", "Together", "In contrast", "There is/There are". Remove such openings where the
  relation is clear from the content; when the opening carries a relation word the check counts (thus, therefore,
  in contrast), keep the relation inside the sentence instead ("A, so B"; "B, unlike A").
- Vary paragraph shape: a paragraph need not open with a topic sentence or close with a summary sentence. Delete a
  closing sentence only when it restates the paragraph.
- Never drop a sentence's content. An automatic check flags any original sentence whose content words are mostly
  missing from the edited paragraph.
"""

REPAIR_ROUNDS = 2   # up to two plain-language repair rounds before any sentence is reverted


def paragraphs(text):
    return [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]


def sentences(par):
    par = " ".join(par.split())
    return [s for s in re.split(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z(\[\"'])", par) if s.strip()]


def edited_block(raw):
    """The edited passage between the markers, or None when the markers are missing."""
    m = re.search(r"<<<EDITED>>>\s*\n?(.*?)\n?\s*<<<END>>>", raw or "", re.S)
    return m.group(1).strip() if m else None


def words_changed_share(src, out):
    """Share of source words not kept in order (1 - LCS / source words), on lower-cased tokens."""
    a, b = re.findall(r"\w+", src.lower()), re.findall(r"\w+", out.lower())
    if not a:
        return 0.0
    import difflib
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    kept = sum(bl.size for bl in sm.get_matching_blocks())
    return 1.0 - kept / len(a)


# ---------------------------------------------------------------- findings

def sentence_findings(results, min_severity=1):
    """check output (diagnose_document results) -> numbered findings, plus document-level counts."""
    out = []
    for r in results:
        if r.get("severity_total", 0) < min_severity:
            continue
        for d in r["diagnoses"]:
            out.append({"sentence": r["index"] + 1, "rule": d.get("rule_id") or "?",
                        "cause": d["root_cause"], "span": str(d.get("span", ""))[:200],
                        "why": d.get("why", ""), "fix": d.get("rewrite_strategy", "")})
    return out


def structure_findings(res):
    return [{"category": f["category"], "pattern": f["pattern"], "span": f["span"][:300], "note": f["note"]}
            for f in res.get("findings", [])]


QUICK_SCAN_SECTIONS = {"abstract", "introduction", "related_work", "method", "results",
                       "discussion", "limitations", "conclusion", "unknown"}
QUICK_SCAN_SECTION = {"experiments": "method", "theory": "unknown"}


def scan_findings(text, section="unknown"):
    """Quick scan in-process, through its JSON output, with rare words on."""
    import contextlib
    import io
    import tempfile
    from . import quick_scan
    with tempfile.TemporaryDirectory() as td:
        p, j = os.path.join(td, "t.md"), os.path.join(td, "s.json")
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(text)
        # quick_scan accepts a fixed section list; inferred sections such as
        # "experiments" or "theory" map to their closest accepted value.
        scan_section = QUICK_SCAN_SECTION.get(section, section)
        if scan_section not in QUICK_SCAN_SECTIONS:
            scan_section = "unknown"
        with contextlib.redirect_stdout(io.StringIO()):
            quick_scan.main([p, "--section", scan_section, "--json", j, "--rare-words"])
        with open(j, encoding="utf-8") as fh:
            data = json.load(fh)
    items = data.get("findings", data if isinstance(data, list) else [])
    return [{"category": f.get("category", ""), "pattern": f.get("pattern", ""),
             "span": str(f.get("span", ""))[:200], "severity": f.get("severity", ""), "note": f.get("note", "")}
            for f in items]


CHAT_DERIVED_DATA_MESSAGE = ("not shipped in the public build: the assistant-chat word lists and the "
                             "assistant-contrast TF-IDF evidence were derived from private chats")

_WORDLISTS = None


def load_word_lists():
    """Every bundled forensic word list, as name -> {term: evidence}. Loaded once."""
    global _WORDLISTS
    if _WORDLISTS is not None:
        return _WORDLISTS
    lists = {}
    from .slop_terms import TERM_INDEX
    for term, e in TERM_INDEX.items():
        lists.setdefault("slop-term tier %d (%s)" % (e["tier"], e["label"]), {})[term.lower()] = e["evidence"]
    lex = os.path.join(WL, "lexicon")
    for sub in sorted(os.listdir(lex)):
        d = os.path.join(lex, sub)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if not (f.startswith("machine_distinctive_") and f.endswith(".csv")):
                continue
            with open(os.path.join(d, f), encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    t = (row.get("term") or "").strip().lower()
                    if t:
                        lists.setdefault("%s/%s" % (sub, f[:-4]), {})[t] = "log-odds z %s" % row.get("z_logodds")
    for f in ("subject_controlled_words.csv", "subject_controlled_adjectives_adverbs.csv"):
        with open(os.path.join(lex, f), encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("verdict") == "supported":
                    lists.setdefault(f[:-4], {})[row["term"].lower()] = "log-odds z %s" % row.get("z_logodds")
    human = set()
    for sub in sorted(os.listdir(lex)):
        d = os.path.join(lex, sub)
        if os.path.isdir(d):
            for f in os.listdir(d):
                if f.startswith("human_distinctive_") and f.endswith(".csv"):
                    with open(os.path.join(d, f), encoding="utf-8") as fh:
                        human |= {(r.get("term") or "").strip().lower() for r in csv.DictReader(fh)}
    _WORDLISTS = {"lists": lists, "human_distinctive": human}
    return _WORDLISTS


def wordlist_hits(text):
    """Terms from every bundled list that occur in the text (whole-word match), excluding terms that a
    human-distinctive list also contains. Returns term -> sorted list names, and list name -> count."""
    W = load_word_lists()
    low = " " + " ".join(re.findall(r"[a-z0-9'\-]+", text.lower())) + " "
    by_term, by_list = {}, {}
    for name, terms in W["lists"].items():
        for t in terms:
            if t not in W["human_distinctive"] and (" %s " % t) in low:
                by_term.setdefault(t, []).append(name)
                by_list[name] = by_list.get(name, 0) + 1
    return {k: sorted(v) for k, v in sorted(by_term.items())}, by_list




def vocabulary_evidence(text, z_min=2.0, top=40):
    """Assistant-contrast TF-IDF evidence. Not part of the public build, which ships no data
    derived from assistant chats, so it returns no findings."""
    return []


# ---------------------------------------------------------------- measurement targets

NO_EDIT_FAMILIES = {"size and density", "cross-parser agreement", "preservation", "embeddings", "authorship profiles"}


def measurement_targets(features, words, reference, register, min_effect=0.2, min_dev=0.5):
    """Compare every engine measurement with the human reference for this kind of text.

    reference: key -> {"coef": [b0, b1, b2] (length adjustment on log1p(words)), "sd": human
    residual SD, "effect": (model mean - human mean) / human SD after adjustment}.
    Returns (targets, checked): targets deviate toward model text by at least min_dev human SD on
    a measurement whose model-human effect is at least min_effect; checked records every
    implemented engine capability with its outcome and reason.
    """
    L = math.log1p(max(1, words))
    targets, checked = [], {}
    for row in register:
        key = row.get("key", row["name"])
        v = features.get(key)
        ref = reference.get(key)
        if v is None or (isinstance(v, float) and not math.isfinite(v)):
            checked[key] = {"fired": False, "target": False, "reason": "null for this text"}
            continue
        if not isinstance(v, (int, float)):
            checked[key] = {"fired": False, "target": False, "reason": "not a number"}
            continue
        if ref is None or not ref.get("sd"):
            checked[key] = {"fired": False, "target": False, "reason": "no human reference for this kind of text"}
            continue
        b = ref["coef"]
        z = (v - (b[0] + b[1] * L + b[2] * L * L)) / ref["sd"]
        eff = ref["effect"]
        if abs(eff) < min_effect:
            checked[key] = {"fired": False, "target": False, "z": z, "reason": "no direction: model and human texts differ by less than %.1f SD" % min_effect}
            continue
        toward = z * (1 if eff > 0 else -1)
        fired = toward >= min_dev
        editable = row["family"] not in NO_EDIT_FAMILIES
        checked[key] = {"fired": fired, "target": fired and editable, "z": z, "toward_model": toward,
                        "reason": None if editable else "measurement only: family %s has no possible edit" % row["family"]}
        if fired and editable:
            targets.append({"key": key, "family": row["family"], "definition": row["definition"],
                            "direction": "too high" if eff > 0 else "too low", "z": round(z, 2),
                            "toward_model_sd": round(toward, 2), "effect": round(eff, 2)})
    return targets, checked


def toward_model(features, words, reference, key):
    ref = reference.get(key)
    v = features.get(key)
    if ref is None or v is None or not isinstance(v, (int, float)) or not ref.get("sd"):
        return None
    L = math.log1p(max(1, words))
    b = ref["coef"]
    return (v - (b[0] + b[1] * L + b[2] * L * L)) / ref["sd"] * (1 if ref["effect"] > 0 else -1)


# ---------------------------------------------------------------- prompts

def _numbered(text):
    lines, n = [], 0
    for pi, p in enumerate(paragraphs(text), 1):
        for s in sentences(p):
            n += 1
            lines.append("S%d (paragraph %d): %s" % (n, pi, s))
    return "\n".join(lines)


def build_prompt(text, sent_f, struct_f, scan_f=None, word_hits=None, targets=None, kind="academic", vocab=None):
    parts = ["You are editing a passage so that it reads as natural %s writing by a careful human author. "
             "A writing-analysis suite measured the passage. Fix what it found, using the allowed operations, "
             "and keep the meaning exactly." % ("academic" if kind == "academic" else "human")]
    parts.append(RULES)
    parts.append("Sentence diagnoses from the suite's check (sentence numbers refer to the numbered list below). "
                 "Each gives the rule, the problem and the suite's fix:")
    parts.append("\n".join("- S%d [%s] %s: \"%s\". %s Fix: %s" % (f["sentence"], f["rule"], f["cause"], f["span"], f["why"], f["fix"])
                           for f in sent_f) or "- none")
    counts = {}
    for f in sent_f:
        counts[f["cause"]] = counts.get(f["cause"], 0) + 1
    parts.append("Document-level pattern counts across the whole passage: " +
                 ("; ".join("%s: %d" % kv for kv in sorted(counts.items(), key=lambda x: -x[1])) or "none"))
    parts.append("Structure findings (restatement, claims without evidence, low-information sentences):")
    parts.append("\n".join("- [%s, %s] \"%s\". %s" % (f["category"], f["pattern"], f["span"], f["note"]) for f in struct_f) or "- none")
    if scan_f is not None:
        parts.append("Quick-scan findings (response residue, house style, caveat placement, stacked hedges, the "
                     "self-sabotage screen, over-flag terms, words rare in academic papers):")
        parts.append("\n".join("- [%s] %s: \"%s\". %s" % (f["severity"], f["category"] + (", " + f["pattern"] if f["pattern"] else ""),
                                                         f["span"], f["note"]) for f in scan_f) or "- none")
    if word_hits is not None:
        parts.append("Words and phrases from the suite's forensic word lists (over-represented in model text). Replace each "
                     "with the plain word an author in the field would use, or delete it, where that keeps the meaning; "
                     "never replace a defined technical term:")
        parts.append("\n".join("- %s (%d list%s: %s)" % (w, len(ls), "" if len(ls) == 1 else "s", "; ".join(ls[:3]) + ("; ..." if len(ls) > 3 else ""))
                               for w, ls in word_hits.items()) or "- none")
    if vocab is not None:
        parts.append("Vocabulary contrast (TF-IDF against 225 academic papers, with the assistant-versus-academic log-odds z): "
                     "these words carry much of the passage's weight and lean to assistant text. Prefer the plain word an "
                     "author in the field would use where it keeps the meaning:")
        parts.append("\n".join("- %s: %d use(s), TF-IDF %.1f, log-odds z %+.1f, in %d of 225 papers" % (
            v["word"], v["count"], v["tfidf"], v["logodds_z"], v["academic_papers"]) for v in vocab) or "- none")
    if targets is not None:
        parts.append("Measured writing properties where this passage sits on the model side of human %s writing "
                     "(value in human standard deviations from the human level, adjusted for length). Move each "
                     "toward the human level where the content allows; do not pad or cut content to do it:" % kind)
        fam = {}
        for t in targets:
            fam.setdefault(t["family"], []).append(t)
        lines = []
        for f, ts in sorted(fam.items()):
            lines.append("%s:" % f)
            if f.startswith("academic dimension group"):
                # the definition is already a plain instruction; groups sharing one instruction are listed once
                by = {}
                for t in ts:
                    by.setdefault(t["definition"], []).append(abs(t["z"]))
                for d, zs in sorted(by.items(), key=lambda x: -max(x[1])):
                    lines.append("  - %s (%d measured group%s, up to %.1f SD from the human papers)" % (d, len(zs), "" if len(zs) == 1 else "s", max(zs)))
                continue
            for t in ts:
                lines.append("  - %s (%s): %s, %+.1f SD from the human level" % (t["key"], t["definition"], t["direction"], t["z"]))
        parts.append("\n".join(lines) or "- none")
    parts.append("The passage, numbered by sentence for reference:\n" + _numbered(text))
    parts.append("The passage as it must be edited (keep this paragraph structure):\n\n" + text)
    parts.append(OUTPUT)
    return "\n\n".join(parts)


def _class_words(k):
    """Member words of a protected count class for a readable repair request."""
    ws = pc.class_words(k)
    return "'%s'" % k if not ws else "a word of the kind " + "/".join("'%s'" % w for w in ws[:6])


def _plain_problem(p):
    cat = p.get("category")
    if cat == "contrast lost":
        return ("paragraph %s: the edit LOST a contrast carried by punctuation. In \"%s\" the two clauses oppose each "
                "other; keep the semicolon or colon, or state the contrast with a word such as 'but' or 'yet'." % (
                    p.get("paragraph", "?"), p.get("sentence", "")))
    if cat == "condition split":
        return ("paragraph %s: the edit SPLIT a condition. In \"%s\" both parts after the condition word belong to one "
                "condition; keep them in one sentence." % (p.get("paragraph", "?"), p.get("sentence", "")))
    if cat == "deleted sentence":
        return ("paragraph %s: the edit DELETED the content of this original sentence: \"%s\". Put its content back "
                "(it may be reworded and joined to a neighbouring sentence)." % (p.get("paragraph", "?"), p.get("sentence", "")))
    if p.get("missing") or p.get("added"):
        def fmt(x):
            if isinstance(x, dict):
                return ", ".join("%s (x%s)" % (_class_words(k), v) for k, v in x.items())
            return ", ".join("'%s'" % (v if not isinstance(v, (list, tuple)) else " ".join(map(str, v))) for v in x)
        miss, add = fmt(p.get("missing") or {}), fmt(p.get("added") or {})
        s = "paragraph %s, %s:" % (p.get("paragraph", "?"), cat)
        if miss: s += " the edit LOST %s; put it back inside the edited sentences." % miss
        if add: s += " the edit ADDED %s that the original lacks; remove it or use a neutral word." % add
        return s
    if cat == "length":
        return "paragraph %s: too long (%.2f times the original, limit %.2f); shorten the edited wording." % (
            p.get("paragraph", "?"), p.get("ratio", 0), p.get("cap", 0))
    return "paragraph %s, %s: %s" % (p.get("paragraph", "?"), cat, json.dumps({k: v for k, v in p.items() if k != "category"}, ensure_ascii=False)[:300])


def build_repair_prompt(source, candidate, problems):
    lines = ["- " + _plain_problem(p) for p in problems]
    return ("An edited passage failed an automatic preservation check. Fix ONLY the listed failures. Keep every other "
            "edit, including sentence splits, merges and reordering: do NOT go back to the original sentence structure. "
            "Restore a lost word inside the new sentence (for example 'A. This is because B' restores 'because'); "
            "restore a changed number, name or citation exactly as in the original.\n\n"
            + RULES + "\nFailures:\n" + "\n".join(lines) + "\n\nORIGINAL passage:\n\n" + source +
            "\n\nEDITED passage to repair:\n\n" + candidate + "\n\n" + OUTPUT)


def build_followup_prompt(source, current, missed, structure=None):
    if structure is not None:   # measured structure items join the second round
        lines = ["  - %s (%s): still %s, %+.1f SD from the human level" % (t["key"], t["definition"], t["direction"], t["z_after"])
                 for t in missed]
        return ("This passage was edited once. The measured properties and structure items below did not move toward "
                "human writing. Edit the passage again to move them, without undoing the earlier edits and without "
                "changing meaning.\n\n" + RULES + "\n" + STRUCTURE_RULES + "\nProperties still on the model side:\n"
                + ("\n".join(lines) or "  - none") + "\nStructure items measured on the current edit:\n"
                + ("\n".join("  - " + x for x in structure) or "  - none") + "\n\nORIGINAL passage (for meaning):\n\n"
                + source + "\n\nCURRENT edited passage (edit this one):\n\n" + current + "\n\n" + OUTPUT)
    lines = ["  - %s (%s): still %s, %+.1f SD from the human level" % (t["key"], t["definition"], t["direction"], t["z_after"])
             for t in missed]
    return ("This passage was edited once. These measured properties did not move toward human writing. Edit the "
            "passage again to move them, without undoing the earlier edits and without changing meaning.\n\n" + RULES +
            "\nProperties still on the model side:\n" + "\n".join(lines) + "\n\nORIGINAL passage (for meaning):\n\n" + source +
            "\n\nCURRENT edited passage (edit this one):\n\n" + current + "\n\n" + OUTPUT)


# ---------------------------------------------------------------- contract, repair and revert

def contract_problems(source, candidate):
    """Paragraph-by-paragraph preservation contract. A paragraph-count change is itself a failure."""
    ps, pc_ = paragraphs(source), paragraphs(candidate)
    if len(ps) != len(pc_):
        return [{"category": "paragraph count", "kind": "paragraph count changed", "source": len(ps), "candidate": len(pc_)}], []
    probs, per = [], []
    for i, (a, b) in enumerate(zip(ps, pc_)):
        pp = paragraph_problems(a, b)   # contract plus deleted-sentence check
        per.append("reject" if pp else "accept")
        for p in pp:
            probs.append(dict(p, paragraph=i + 1))
    return probs, per


def _overlap(a, b):
    A, B = set(re.findall(r"\w{3,}", a.lower())), set(re.findall(r"\w{3,}", b.lower()))
    return len(A & B) / max(1, len(A | B))


def revert_offending(source_par, cand_par):
    """Revert as few candidate sentences as possible to their source sentences until the paragraph
    passes the contract. Each candidate sentence is mapped to the source sentence it overlaps most;
    groups of candidate sentences mapped to the same source sentence revert together. Greedy: at
    each step revert the group whose revert removes the most problems. Returns (paragraph, n_reverted,
    whole_paragraph_reverted)."""
    def nprob(t):
        return len(paragraph_problems(source_par, t))   # includes deleted sentences
    S, C = sentences(source_par), sentences(cand_par)
    if not S or not C:
        return source_par, len(S), True
    owner = [max(range(len(S)), key=lambda j: _overlap(c, S[j])) for c in C]
    reverted = set()

    def render():
        # a reverted source sentence with no rewritten counterpart (deleted by the edit) is re-inserted
        # before the first candidate sentence whose source sentence comes after it, or at the end
        out, done = [], set()
        orphans = sorted(j for j in reverted if j not in owner); oi = 0
        for i, c in enumerate(C):
            j = owner[i]
            while oi < len(orphans) and orphans[oi] < j:
                out.append(S[orphans[oi]]); oi += 1
            if j in reverted:
                if j not in done:
                    out.append(S[j]); done.add(j)
            else:
                out.append(c)
        out.extend(S[k] for k in orphans[oi:])
        return " ".join(out)
    cur = nprob(render())
    while cur:
        best = None
        for j in sorted(set(range(len(S))) - reverted):   # deleted sentences are candidates too
            reverted.add(j)
            n = nprob(render())
            reverted.discard(j)
            if best is None or n < best[0]:
                best = (n, j)
        if best is None or best[0] >= cur:
            return source_par, len(S), True
        reverted.add(best[1]); cur = best[0]
    return render(), len(reverted), False


def finalize(source, candidate):
    """Apply sentence-level reverts to every failing paragraph. Returns (text, report)."""
    ps, pc_ = paragraphs(source), paragraphs(candidate)
    if len(ps) != len(pc_):
        return source, {"reverted": "whole passage", "reason": "paragraph count changed"}
    out, rep = [], {"sentences_reverted": 0, "paragraphs_reverted_whole": 0, "paragraphs_with_reverts": 0}
    for a, b in zip(ps, pc_):
        if not paragraph_problems(a, b):
            out.append(b); continue
        t, n, whole = revert_offending(a, b)
        out.append(t)
        rep["sentences_reverted"] += n
        rep["paragraphs_reverted_whole"] += int(whole)
        rep["paragraphs_with_reverts"] += 1
    return "\n\n".join(out), rep


def contract_round(source, raw_candidate, provider, max_tokens, log):
    """Contract, up to REPAIR_ROUNDS repair rounds on failure, then sentence reverts.
    Returns the final text."""
    cand = raw_candidate
    probs, _ = contract_problems(source, cand)
    log.append({"step": "contract", "n_problems": len(probs), "categories": sorted({p["category"] for p in probs}), "problems": probs[:30]})
    for rnd in range(REPAIR_ROUNDS):
        if not probs:
            break
        r = provider(build_repair_prompt(source, cand, probs), max_tokens)
        log.append({"step": "repair_call", "repair_round": rnd + 1, **{k: r.get(k) for k in ("stop_reason", "input_tokens", "output_tokens", "cost_usd", "cache_read_tokens", "cache_write_tokens", "error")}})
        rep = edited_block(r.get("text")) if not r.get("error") else None
        if not rep:
            break
        cand = rep
        probs, _ = contract_problems(source, cand)
        log.append({"step": "contract_after_repair", "repair_round": rnd + 1, "n_problems": len(probs), "candidate": cand,
                    "categories": sorted({p["category"] for p in probs}), "problems": probs[:30]})
    if probs:
        cand, report = finalize(source, cand)
        log.append({"step": "revert", **report})
    return cand


# ---------------------------------------------------------------- the pipeline

NON_ENGINE_DETECTORS = {
    # capability name -> function(analysis) -> number of hits (fired when > 0; moved when the output has fewer)
    "self_sabotage.54_entries": lambda a: sum(1 for f in a.get("scan", []) if f["category"] in (
        "caveat placement", "contribution undercutting", "stacked hedging", "secondary criterion framed as defeat",
        "unanswered rival explanation")) + sum(1 for f in a["sentence_findings"] if f["rule"].startswith("G") or "sabotage" in f["cause"]),
    "slop_terms.empirical_tiers": lambda a: sum(1 for w, ls in a.get("word_hits", {}).items() if any(l.startswith("slop-term") for l in ls)),
    "academic_wordfreq.zipf_lookup": lambda a: sum(1 for f in a.get("scan", []) if "rare" in (f["category"] + f["pattern"]).lower()),
    "academic_wordfreq.tfidf_evidence": lambda a: len(a.get("vocab", [])),
    "sklearn.tfidf_tuple_contrast": lambda a: sum(1 for w, ls in a.get("word_hits", {}).items() if any("distinctive" in l for l in ls)),
    "structure.proposition_redundancy": lambda a: sum(1 for f in a["structure_findings"] if f["category"] == "proposition redundancy"),
    "networkx.proposition_repetition_graph": lambda a: sum(1 for f in a["structure_findings"] if f["category"] == "proposition redundancy"),
    "structure.relation_graph_summary": lambda a: sum(1 for f in a["structure_findings"] if f["category"] == "claim without evidence in its paragraph"),
    "networkx.discourse_graph_metrics": lambda a: sum(1 for f in a["structure_findings"] if f["category"] == "claim without evidence in its paragraph"),
    "spacy.number_and_citation_density": lambda a: sum(1 for f in a["structure_findings"] if f["category"] == "claim without evidence in its paragraph"),
    "structure.information_density_per_sentence": lambda a: sum(1 for f in a["structure_findings"] if f["category"] == "information density"),
    "structure.density_raising_recommendation": lambda a: sum(1 for f in a["structure_findings"] if f["category"] == "information density"),
    "density.new_entity_per_sentence": lambda a: sum(1 for f in a["structure_findings"] if f["category"] == "information density"),
}
NON_ENGINE_NO_TARGET = {
    "spacy.verb_valency_frames": "measurement only: argument frames describe the text and carry no direction",
    "pyphen.hyphenation_syllables": "used inside the syllable measurements, which are targeted as engine keys",
    "embedding.sentence_semantic": "embedding model not cached on the run host; the channel reports null",
    "structure.embedding_redundancy": "embedding model not cached on the run host; the channel reports null",
    "nli.bidirectional_entailment": "preservation measurement, not a style target",
}


def analyze_passage(text, analyzer, mode="native", section="unknown"):
    """Every analysis the mode uses, on the whole passage. JSON-serializable."""
    a = {"mode": mode, "words": len(text.split())}
    res = analyzer.diagnose(text, section=section)
    a["n_sentences"] = len(res)
    a["sentence_findings"] = sentence_findings(res)
    a["structure_findings"] = structure_findings(analyzer.structure(text))
    if mode == "strengthened":
        a["scan"] = scan_findings(text, section=section)
        a["word_hits"], a["word_list_counts"] = wordlist_hits(text)
        a["vocab"] = vocabulary_evidence(text)
        a["features"] = {k: v for k, v in analyzer.profile(text).items() if not k.startswith("_")}
    return a


def non_engine_coverage(a_in, a_out, other_rows):
    rules_in = {f["rule"] for f in a_in["sentence_findings"]}
    cov = {}
    for r in other_rows:
        name = r["name"]
        if name.startswith("rule."):
            rid = name.split(".", 1)[1]
            n_in = sum(1 for f in a_in["sentence_findings"] if f["rule"] == rid)
            n_out = None if a_out is None else sum(1 for f in a_out["sentence_findings"] if f["rule"] == rid)
            note = None
            if rid in ("D1", "D6", "D7", "D9") and n_in == 0:
                note = "needs the pre-edit source for its full form; standalone cues only"
            cov[name] = {"fired": n_in > 0, "target": n_in > 0, "hits_in": n_in, "hits_out": n_out,
                         "moved": None if n_out is None or n_in == 0 else n_out < n_in, "reason": note}
        elif name in NON_ENGINE_DETECTORS:
            f = NON_ENGINE_DETECTORS[name]
            n_in = f(a_in)
            n_out = None if a_out is None else f(a_out)
            cov[name] = {"fired": n_in > 0, "target": n_in > 0, "hits_in": n_in, "hits_out": n_out,
                         "moved": None if n_out is None or n_in == 0 else n_out < n_in, "reason": None}
        else:
            cov[name] = {"fired": False, "target": False, "reason": NON_ENGINE_NO_TARGET.get(name, "no detector output")}
    del rules_in
    return cov


def _call_log(step, r):
    return {"step": step, **{k: r.get(k) for k in ("stop_reason", "input_tokens", "output_tokens", "cost_usd", "cache_read_tokens", "cache_write_tokens", "error")}}


def run(text, analysis, provider, kind="academic", reference=None, register=None, profile=None,
        max_tokens=16000):
    """Rewrite one passage from its precomputed analysis (analyze_passage).

    provider(prompt, max_tokens) -> {"text", "stop_reason", ...} or {"error"}.
    profile(text) -> engine v7 measurements; needed only in strengthened mode (re-measurement).
    """
    mode = analysis["mode"]
    log = []
    targets = checked = None
    if mode == "strengthened":
        targets, checked = measurement_targets(analysis["features"], analysis["words"], reference, register)
    prompt = build_prompt(text, analysis["sentence_findings"], analysis["structure_findings"], analysis.get("scan"),
                          analysis.get("word_hits"), targets, kind, analysis.get("vocab"))
    r = provider(prompt, max_tokens)
    log.append(_call_log("rewrite_call", r))
    first = edited_block(r.get("text")) if not r.get("error") else None
    base = {"mode": mode, "prompt_chars": len(prompt), "n_targets": None if targets is None else len(targets)}
    if first is None:
        st = "cut_off" if r.get("stop_reason") in ("max_tokens", "length", "max_output_tokens") else (
            "request_failed" if r.get("error") else "no_edited_markers")
        return dict(base, text=None, status=st, log=log)
    final = contract_round(text, first, provider, max_tokens, log)
    out = dict(base, model_output_round1=first)
    if mode == "strengthened":
        fo = {k: v for k, v in profile(final).items() if not k.startswith("_")}
        w2 = len(final.split())
        missed = []
        for t in targets:
            a = toward_model(fo, w2, reference, t["key"])
            t["toward_model_after_round1"] = None if a is None else round(a, 2)
            t["moved_round1"] = a is not None and a < t["toward_model_sd"]
            if not t["moved_round1"] and a is not None:
                missed.append(dict(t, z_after=a if t["direction"] == "too high" else -a))
        log.append({"step": "remeasure", "n_targets": len(targets), "moved": sum(t["moved_round1"] for t in targets)})
        out["round1_text"] = final
        if missed:
            r2 = provider(build_followup_prompt(text, final, missed), max_tokens)
            log.append(_call_log("round2_call", r2))
            sec = edited_block(r2.get("text")) if not r2.get("error") else None
            if sec:
                final = contract_round(text, sec, provider, max_tokens, log)
                fo = {k: v for k, v in profile(final).items() if not k.startswith("_")}
                w2 = len(final.split())
        for t in targets:
            a = toward_model(fo, w2, reference, t["key"])
            t["toward_model_final"] = None if a is None else round(a, 2)
            t["moved_final"] = a is not None and a < t["toward_model_sd"]
        out.update(targets=targets, checked=checked, features_out=fo)
    out.update(text=final, status="ok", log=log)
    return out


class SuiteAnalyzer:
    """The suite's own analyses, in-process: engine v7 (spaCy en_core_web_trf), check, structure."""

    def __init__(self, want_coref=True, want_stanza=True, want_benepar=True, use_gpu=True):
        from .features_v7 import EngineV7
        self.engine = EngineV7(want_coref=want_coref, want_stanza=want_stanza, want_benepar=want_benepar, use_gpu=use_gpu)

    def diagnose(self, text, section="unknown"):
        from .sentence_diagnose import diagnose_document
        return diagnose_document(self.engine.nlp(text[:200000]), section=section, raw_text=text)

    def structure(self, text):
        from . import paragraph_analysis as pa
        return pa.analyze(text, nlp=self.engine.nlp, use_embeddings=False)

    def profile(self, text):
        return self.engine.profile(text)


def implemented_engine_capabilities():
    with open(os.path.join(HERE, "data", "capability_register.json"), encoding="utf-8") as fh:
        rows = json.load(fh)["rows"]
    imp = [r for r in rows if r["coverage"] == "implemented"]
    eng, other = [], []
    for r in imp:
        m = re.match(r"feature engine key `([^`]+)`", r["where"])
        if m:
            eng.append(dict(r, key=m.group(1)))
        else:
            other.append(r)
    return eng, other


# ---------------------------------------------------------------- whole-document mode
# Design: analysis runs once on the WHOLE document; rewriting proceeds section by section, each
# request carrying the whole document as context plus every document-level finding and the findings located in
# that section; the preservation contract runs on each section and on the whole rewritten document. Paragraph
# count and order are preserved, so any passage can be cut from the same location of the rewritten document.

SECTION_WORDS = 900


def split_sections(text, max_words=SECTION_WORDS):
    """Consecutive paragraphs grouped into sections of at most max_words (a longer paragraph is its own section).
    Returns a list of (first_paragraph_index, [paragraphs])."""
    ps, out, cur, start, n = paragraphs(text), [], [], 0, 0
    for i, p in enumerate(ps):
        w = len(p.split())
        if cur and n + w > max_words:
            out.append((start, cur)); cur, n, start = [], 0, i
        cur.append(p); n += w
    if cur:
        out.append((start, cur))
    return out


def term_list(text, top=40):
    """Canonical terms of the whole document: acronyms, capitalized multiword names and repeated content bigrams."""
    acr = re.findall(r"\b[A-Z][A-Za-z0-9]*[A-Z][A-Za-z0-9\-]*\b", text)
    caps = re.findall(r"\b(?:[A-Z][a-z]+(?:[- ][A-Z][a-z]+)+)\b", text)
    stop = set("the a an of to in for on and or with by from as at is are be this that these those we our it its which".split())
    toks = [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z\-]+", text)]
    bi = {}
    for a, b in zip(toks, toks[1:]):
        if a not in stop and b not in stop and len(a) > 3 and len(b) > 3:
            bi[a + " " + b] = bi.get(a + " " + b, 0) + 1
    cnt = {}
    for t in acr + caps:
        cnt[t] = cnt.get(t, 0) + 1
    terms = [t for t, n in sorted(cnt.items(), key=lambda x: -x[1]) if n >= 2][:top]
    terms += [t for t, n in sorted(bi.items(), key=lambda x: -x[1]) if n >= 3][: top // 2]
    return terms


def _sentence_paragraph_map(text):
    """Global sentence number (1-based, as in sentence_findings) -> paragraph index, using the same splitter as the
    numbered list. diagnose_document numbers spaCy sentences; this maps by order and is approximate when the two
    splitters disagree, so findings are also matched by span text."""
    m, n = {}, 0
    for pi, p in enumerate(paragraphs(text)):
        for _ in sentences(p):
            n += 1; m[n] = pi
    return m


def _in_section(span, sec_text):
    s = " ".join(str(span).split())[:80]
    return bool(s) and s in " ".join(sec_text.split())


def section_findings(analysis, doc_text, first, pars):
    """Findings located in one section (matched by span text), and the document-level ones."""
    sec = "\n\n".join(pars)
    smap = _sentence_paragraph_map(doc_text)
    lo, hi = first, first + len(pars) - 1
    sent = [f for f in analysis["sentence_findings"] if _in_section(f["span"], sec) or lo <= smap.get(f["sentence"], -1) <= hi]
    struct_local = [f for f in analysis["structure_findings"] if _in_section(f["span"], sec)]
    struct_doc = [f for f in analysis["structure_findings"] if f not in struct_local and f["category"] == "proposition redundancy"]
    scan = analysis.get("scan")
    scan_local = None if scan is None else [f for f in scan if _in_section(f["span"], sec) or f["category"] in ("house style",)]
    wh = analysis.get("word_hits")
    low = " " + " ".join(re.findall(r"[a-z0-9'\-]+", sec.lower())) + " "
    wh_local = None if wh is None else {w: ls for w, ls in wh.items() if (" %s " % w) in low}
    voc = analysis.get("vocab")
    voc_local = None if voc is None else [v for v in voc if (" %s " % v["word"]) in low]
    return sent, struct_local, struct_doc, scan_local, wh_local, voc_local


def build_section_prompt(doc_text, first, pars, analysis, targets, kind, terms):
    sent, sl, sd, scan, wh, voc = section_findings(analysis, doc_text, first, pars)
    sec = "\n\n".join(pars)
    counts = {}
    for f in analysis["sentence_findings"]:
        counts[f["cause"]] = counts.get(f["cause"], 0) + 1
    body = build_prompt(sec, sent, sl, scan, wh, targets, kind, voc)
    head = ("This request edits ONE SECTION (paragraphs %d to %d) of a longer document. The whole document is given "
            "first for context only; edit only the section at the end and return only that section, with the same "
            "number of paragraphs (%d).\n\nDocument-level findings measured on the WHOLE document (apply them to this "
            "section where they occur):\n- pattern counts across the whole document: %s\n- restatements across the "
            "document: %s\n- canonical terms of the document (keep them exactly; do not vary them): %s\n\n"
            "WHOLE DOCUMENT (context only, do not return it):\n\n%s\n\n===== END OF CONTEXT =====\n\n" % (
                first + 1, first + len(pars), len(pars),
                "; ".join("%s: %d" % kv for kv in sorted(counts.items(), key=lambda x: -x[1])) or "none",
                " | ".join(f["span"][:160] + " (" + f["note"][:120] + ")" for f in sd[:20]) or "none",
                ", ".join(terms) or "none", doc_text))
    return head + body.replace("The passage", "The section")


def standalone_section_prompt(standalone, doc_text, first, pars, terms):
    sec = "\n\n".join(pars)
    prefix = (standalone + "\n\nDOCUMENT CONTEXT (the whole document, for context only; do not return it). Canonical terms "
              "of the document, keep them exactly: %s\n\n%s\n\n===== END OF CONTEXT =====" % (", ".join(terms) or "none", doc_text))
    return prefix + CACHE_MARK + ("TEXT (paragraphs %d to %d of the document; return the edited version of exactly these %d "
                                  "paragraphs between the markers):\n\n%s" % (first + 1, first + len(pars), len(pars), sec))


def run_document(doc_text, analysis, provider, mode, kind="academic", reference=None, register=None, profile=None,
                 max_tokens=16000, standalone=None, section_words=SECTION_WORDS, parallel=1):
    """Whole-document rewrite. mode: standalone | native | strengthened. Returns final document, per-section log,
    whole-document contract result and (strengthened) the targets with before/after values."""
    secs = split_sections(doc_text, section_words)
    terms = term_list(doc_text)
    targets = checked = None
    if mode == "strengthened":
        targets, checked = measurement_targets(analysis["features"], analysis["words"], reference, register)
    log, out_pars, statuses = [], [], []

    def do_section(first, pars, prompt_fn):
        """Returns (text, status, section log). Sections are independent in round 1 (each sees the whole source
        document), so they may run in parallel; logs are merged in section order."""
        src = "\n\n".join(pars); slog = []
        r = provider(prompt_fn(first, pars), max_tokens)
        cand = edited_block(r.get("text")) if not r.get("error") else None
        slog.append(dict(_call_log("section_call", r), section_first=first, n_pars=len(pars), candidate=cand,
                         reply_tail=None if cand is not None else (r.get("text") or "")[-600:],
                         reply_after_edit=(r.get("text") or "").split("<<<END>>>", 1)[-1][:6000] if cand is not None else None))
        if cand is None:
            st = ("cut_off" if r.get("stop_reason") in ("max_tokens", "length", "max_output_tokens") else
                  ("content_filtered" if r.get("stop_reason") == "content_filtered" else
                   ("request_failed" if r.get("error") else "no_edited_markers")))
            return src, st, slog  # this section stays original; recorded
        return contract_round(src, cand, provider, max_tokens, slog), "ok", slog

    def run_sections(items):
        if parallel > 1 and len(items) > 1:
            # the first section runs alone so that it writes the shared prompt cache; the others then read it
            # (measured: eight simultaneous first requests each wrote the cache and none read it)
            from concurrent.futures import ThreadPoolExecutor
            first_res = items[0][0](*items[0][1:])
            with ThreadPoolExecutor(min(parallel, len(items) - 1)) as ex:
                return [first_res] + list(ex.map(lambda a: a[0](*a[1:]), items[1:]))
        return [a[0](*a[1:]) for a in items]

    if mode == "standalone":
        fn = lambda f, p: standalone_section_prompt(standalone, doc_text, f, p, terms)
    else:
        fn = lambda f, p: build_section_prompt_cached(doc_text, f, p, analysis, targets, kind, terms)
    for txt, st, slog in run_sections([(do_section, first, pars, fn) for first, pars in secs]):
        out_pars.append(txt); statuses.append(st); log.extend(slog)
    final = "\n\n".join(out_pars)
    res = {"mode": mode, "n_sections": len(secs), "section_status": statuses, "n_terms": len(terms),
           "n_targets": None if targets is None else len(targets)}
    if mode == "strengthened":
        fo = {k: v for k, v in profile(final).items() if not k.startswith("_")}
        w2 = len(final.split()); missed = []
        for t in targets:
            a = toward_model(fo, w2, reference, t["key"])
            t["toward_model_after_round1"] = None if a is None else round(a, 2)
            t["moved_round1"] = a is not None and a < t["toward_model_sd"]
            if not t["moved_round1"] and a is not None:
                missed.append(dict(t, z_after=a if t["direction"] == "too high" else -a))
        log.append({"step": "remeasure", "n_targets": len(targets), "moved": sum(t["moved_round1"] for t in targets)})
        res["round1_text"] = final
        s7 = {f0: structure_followups(spars, cpars, f0) for (f0, spars), (_, cpars) in zip(secs, _regroup(final, secs))}
        log.append({"step": "structure_measure", "items": sum(len(v) for v in s7.values())})
        if missed or any(s7.values()):
            cur_secs = split_sections(final, section_words)
            # same paragraph grouping as the source, because paragraph counts are preserved section by section
            src_secs = secs
            def round2(f0, spars, cpars):
                cur = "\n\n".join(cpars); src = "\n\n".join(spars); slog = []
                r2 = provider("This request edits ONE SECTION of a longer document; return only that section.\n\n"
                              + build_followup_prompt(src, cur, missed, structure=s7.get(f0, [])), max_tokens)
                slog.append(dict(_call_log("round2_section_call", r2), section_first=f0, n_pars=len(spars),
                                 structure_items=len(s7.get(f0, [])), candidate=c2_holder(r2)))
                c2 = edited_block(r2.get("text")) if not r2.get("error") else None
                return (cur if c2 is None else contract_round(src, c2, provider, max_tokens, slog)), "ok", slog
            items = [(round2, f0, spars, cpars) for (f0, spars), (_, cpars) in zip(src_secs, _regroup(final, src_secs))]
            out2 = []
            for txt, _st, slog in run_sections(items):
                out2.append(txt); log.extend(slog)
            del cur_secs
            final = "\n\n".join(out2)
            fo = {k: v for k, v in profile(final).items() if not k.startswith("_")}; w2 = len(final.split())
        for t in targets:
            a = toward_model(fo, w2, reference, t["key"])
            t["toward_model_final"] = None if a is None else round(a, 2)
            t["moved_final"] = a is not None and a < t["toward_model_sd"]
        res.update(targets=targets, checked=checked, features_out=fo)
    whole = whole_document_check(doc_text, final)
    res.update(text=final, status="ok" if "ok" in statuses else (statuses[0] if statuses else "no_sections"),
               whole_document_contract=whole,
               paragraphs_preserved=len(paragraphs(final)) == len(paragraphs(doc_text)), log=log)
    return res


def c2_holder(r):
    """Edited block of a round-2 reply, kept in the log so that diagnoses can see the reply before the contract."""
    return edited_block(r.get("text")) if not r.get("error") else None


def _regroup(final, src_secs):
    """Cut the rewritten document into the source's sections (same paragraph counts)."""
    fp = paragraphs(final); out = []
    for first, pars in src_secs:
        out.append((first, fp[first:first + len(pars)]))
    return out


# ---------------------------------------------------------------- one-pass whole-paper mode
# Design decision: send each paper once (whole body text, all whole-document findings and targets, the
# method's instructions) and get the complete rewritten paper in one reply. The contract runs on the whole paper.
# One repair request carries only the failing paragraphs (original wording, edited wording, the specific failures),
# never the whole paper again; the repaired paragraphs are spliced in, then offending sentences are reverted.
# Fallback when a paper does not fit one reply: the fewest parts, with the shared prefix cache-marked.

CACHE_MARK = "\n\n<<<CACHE_POINT>>>\n\n"   # providers that support prompt caching split the prompt here


def onepass_prompt(doc_text, analysis, targets, kind, mode, standalone=None, part=None):
    terms = term_list(doc_text)
    if mode == "standalone":
        standalone = standalone + ("\n\n" + analysis["extra_instructions"] if analysis.get("extra_instructions") else "")
        head = standalone + "\n\nCanonical terms of the document, keep them exactly: %s" % (", ".join(terms) or "none")
        if part is None:
            return head + CACHE_MARK + "TEXT (the whole paper; return the complete edited paper between the markers):\n\n" + doc_text
        f, pars = part
        return (head + "\n\nWHOLE DOCUMENT (context only):\n\n" + doc_text + CACHE_MARK +
                "TEXT (paragraphs %d to %d; return exactly these %d paragraphs edited):\n\n%s" % (f + 1, f + len(pars), len(pars), "\n\n".join(pars)))
    body = build_prompt(doc_text, analysis["sentence_findings"], analysis["structure_findings"], analysis.get("scan"),
                        analysis.get("word_hits"), targets, kind, analysis.get("vocab"))
    if analysis.get("extra_instructions"):
        body = body.replace(RULES, RULES + "\n" + analysis["extra_instructions"], 1)
    if analysis.get("mode") == "strengthened":
        body = body.replace(RULES, RULES + "\n" + STRUCTURE_RULES, 1)
    if part is None:
        return body.replace("The passage", "The paper") + "\n\nReturn the COMPLETE edited paper, every paragraph, in order."
    f, pars = part
    # findings and the whole paper first (shared, cached), then the part to return
    i = body.index("The passage, numbered by sentence")
    return (body[:i] + "WHOLE PAPER (context; edit only the part named below):\n\n" + doc_text + CACHE_MARK +
            "Return ONLY paragraphs %d to %d, edited, with the same number of paragraphs (%d):\n\n%s\n\n%s" % (
                f + 1, f + len(pars), len(pars), "\n\n".join(pars), OUTPUT))


def repair_failing_paragraphs(source, candidate, provider, max_tokens, log):
    ps, pc_ = paragraphs(source), paragraphs(candidate)
    if len(ps) != len(pc_):
        log.append({"step": "contract", "n_problems": 1, "categories": ["paragraph count"]})
        return source
    bad = {}
    for i, (a, b) in enumerate(zip(ps, pc_)):
        r = _check(a, b, operation=EDIT_OPERATION, backends=None)
        if r["decision"] != "accept":
            bad[i] = [dict(p, paragraph=i + 1) for p in r["problems"]]
    log.append({"step": "contract", "n_problems": sum(len(v) for v in bad.values()), "n_failing_paragraphs": len(bad),
                "categories": sorted({p["category"] for v in bad.values() for p in v}), "problems": [p for v in bad.values() for p in v][:40]})
    if not bad:
        return candidate
    blocks = []
    for i, probs in bad.items():
        blocks.append("<<<P%d>>>\nORIGINAL:\n%s\nEDITED:\n%s\nFAILURES:\n%s" % (i + 1, ps[i], pc_[i], "\n".join("- " + _plain_problem(p) for p in probs)))
    prompt = ("Some edited paragraphs of a paper failed an automatic preservation check. For each paragraph below, fix ONLY the "
              "listed failures, keeping the other edits and the new sentence structure. Restore a lost word inside the new "
              "sentences; restore a changed number, name, citation or quotation exactly.\n\n" + RULES +
              "\n" + "\n\n".join(blocks) + "\n\nReturn each repaired paragraph between its own markers, for example:\n"
              "<<<P3>>>\n<repaired paragraph 3>\n<<<END P3>>>\nReturn every paragraph listed above, nothing else.")
    r = provider(prompt, max_tokens)
    log.append(dict(_call_log("repair_call", r), n_paragraphs_sent=len(bad)))
    out = list(pc_)
    for i in bad:
        m = re.search(r"<<<P%d>>>\s*\n?(.*?)\n?\s*<<<END P%d>>>" % (i + 1, i + 1), r.get("text") or "", re.S)
        if m and m.group(1).strip():
            out[i] = " ".join(m.group(1).split())
    cand2 = "\n\n".join(out)
    fixed, rep = finalize(source, cand2)
    log.append({"step": "revert", **rep})
    return fixed


def run_onepass(doc_text, analysis, provider, mode, kind="academic", reference=None, register=None, profile=None,
                max_tokens=32000, standalone=None, max_onepass_words=11000):
    """One request per paper when it fits (words <= max_onepass_words); otherwise the fewest parts."""
    targets = checked = None
    if mode == "strengthened":
        targets, checked = measurement_targets(analysis["features"], analysis["words"], reference, register)
    log, words = [], len(doc_text.split())
    if words <= max_onepass_words:
        parts = None
    else:
        n = -(-words // max_onepass_words)
        parts = split_sections(doc_text, -(-words // n) + 1)
    if parts is None:
        r = provider(onepass_prompt(doc_text, analysis, targets, kind, mode, standalone), max_tokens)
        cand = edited_block(r.get("text")) if not r.get("error") else None
        log.append(dict(_call_log("onepass_call", r), section_first=0, n_pars=len(paragraphs(doc_text)), candidate=cand,
                        reply_tail=None if cand is not None else (r.get("text") or "")[-600:],
                        reply_after_edit=(r.get("text") or "").split("<<<END>>>", 1)[-1][:6000] if cand is not None else None))
        status = "ok" if cand else ("cut_off" if r.get("stop_reason") in ("max_tokens", "length") else
                                    ("content_filtered" if r.get("stop_reason") == "content_filtered" else
                                     ("request_failed" if r.get("error") else "no_edited_markers")))
        statuses = [status]
        if cand and len(paragraphs(cand)) != len(paragraphs(doc_text)):
            log.append({"step": "paragraph_count_mismatch", "source": len(paragraphs(doc_text)), "candidate": len(paragraphs(cand))})
            cand = None; statuses = ["paragraph_count_changed"]
        first = cand
    else:
        outs, statuses = [], []
        for f, pars in parts:
            r = provider(onepass_prompt(doc_text, analysis, targets, kind, mode, standalone, part=(f, pars)), max_tokens)
            c = edited_block(r.get("text")) if not r.get("error") else None
            ok = c is not None and len(paragraphs(c)) == len(pars)
            log.append(dict(_call_log("part_call", r), section_first=f, n_pars=len(pars), candidate=c if ok else None))
            statuses.append("ok" if ok else (r.get("stop_reason") or "failed"))
            outs.append(c if ok else "\n\n".join(pars))
        first = "\n\n".join(outs)
    res = {"mode": mode, "n_sections": 1 if parts is None else len(parts), "section_status": statuses, "onepass": parts is None,
           "n_targets": None if targets is None else len(targets)}
    if first is None:
        return dict(res, text=None, status=statuses[0], log=log)
    final = repair_failing_paragraphs(doc_text, first, provider, max_tokens, log)
    if mode == "strengthened":
        fo = {k: v for k, v in profile(final).items() if not k.startswith("_")}; w2 = len(final.split()); missed = []
        for t in targets:
            a = toward_model(fo, w2, reference, t["key"])
            t["toward_model_after_round1"] = None if a is None else round(a, 2)
            t["moved_round1"] = a is not None and a < t["toward_model_sd"]
            if not t["moved_round1"] and a is not None:
                missed.append(dict(t, z_after=a if t["direction"] == "too high" else -a))
        log.append({"step": "remeasure", "n_targets": len(targets), "moved": sum(t["moved_round1"] for t in targets)})
        res["round1_text"] = final
        if missed and parts is None:
            r2 = provider(build_followup_prompt(doc_text, final, missed) + "\nReturn the COMPLETE edited paper.", max_tokens)
            sec = edited_block(r2.get("text")) if not r2.get("error") else None
            log.append(dict(_call_log("round2_call", r2), ok=sec is not None))
            if sec and len(paragraphs(sec)) == len(paragraphs(doc_text)):
                final = repair_failing_paragraphs(doc_text, sec, provider, max_tokens, log)
                fo = {k: v for k, v in profile(final).items() if not k.startswith("_")}; w2 = len(final.split())
        for t in targets:
            a = toward_model(fo, w2, reference, t["key"])
            t["toward_model_final"] = None if a is None else round(a, 2)
            t["moved_final"] = a is not None and a < t["toward_model_sd"]
        res.update(targets=targets, checked=checked, features_out=fo)
    whole = _check(doc_text, final, operation=EDIT_OPERATION, backends=None)
    res.update(text=final, status="ok" if "ok" in statuses else statuses[0],
               whole_document_contract={"decision": whole["decision"], "categories": pc.rejected_categories(whole)},
               paragraphs_preserved=len(paragraphs(final)) == len(paragraphs(doc_text)), log=log)
    return res


def build_section_prompt_cached(doc_text, first, pars, analysis, targets, kind, terms):
    """Section request with a shared, cacheable prefix (rules, every finding and target of the WHOLE
    document, the term list and the whole document come first and are identical for every section of the paper;
    the section to edit comes after the cache mark."""
    counts = {}
    for f in analysis["sentence_findings"]:
        counts[f["cause"]] = counts.get(f["cause"], 0) + 1
    sf = cap_low_priority(analysis["sentence_findings"])
    body = build_prompt(doc_text, sf, analysis["structure_findings"], analysis.get("scan"),
                        analysis.get("word_hits"), targets, kind, analysis.get("vocab"))
    if analysis.get("extra_instructions"):
        body = body.replace(RULES, RULES + "\n" + analysis["extra_instructions"], 1)
    if analysis.get("mode") == "strengthened":
        body = body.replace(RULES, RULES + "\n" + STRUCTURE_RULES, 1)
    body = body.replace(RULES, RULES + "\nPriority: the measured academic properties, the structural findings and the reviewer complaints "
                        "come first. Missing determiners are the lowest priority (only the first %d are listed).\n" % E2_CAP, 1)
    i = body.index("The passage, numbered by sentence")
    prefix = (body[:i] + "Document-level pattern counts: %s\nCanonical terms (keep exactly): %s\n\nWHOLE DOCUMENT (context; the "
              "findings above refer to it; you will edit one section of it):\n\n%s" % (
                  "; ".join("%s: %d" % kv for kv in sorted(counts.items(), key=lambda x: -x[1])) or "none", ", ".join(terms) or "none", doc_text))
    return (prefix + CACHE_MARK + "Edit ONLY paragraphs %d to %d below, applying every finding and target above that falls in them. "
            "Return exactly these %d paragraphs, edited, in order:\n\n%s\n\n%s" % (first + 1, first + len(pars), len(pars), "\n\n".join(pars), OUTPUT))


# ---------------------------------------------------------------- whole-document contract and E2 cap

def whole_document_check(source, candidate):
    """Whole-document preservation check without the false alarms of comparing a whole paper as one span (measured on
    the 2-paper pilot: every added 'the' counted as a new name, and near-spelling paired words of unrelated sentences).
    The contract runs per paragraph; count, name, number and protected-span differences are then netted over the whole
    document, so an item moved between paragraphs is not a loss; a near-spelling substitution counts only inside its
    paragraph. Length is checked per paragraph (operation rewrite_paragraph). Returns decision and net categories."""
    from collections import Counter
    ps, pcs = paragraphs(source), paragraphs(candidate)
    if len(ps) != len(pcs):
        return {"decision": "reject", "categories": ["paragraph count"], "net": {}}
    net = {}
    hard = set()
    for a, b in zip(ps, pcs):
        if deleted_sentence_problems(_norm_typo(a), _norm_typo(b)):
            hard.add("deleted sentence")
        for p in _check(a, b, operation=EDIT_OPERATION, backends=None)["problems"]:
            cat = p["category"]
            if cat in ("near_spelling", "length", "function_words"):
                hard.add(cat); continue
            m, ad = p.get("missing") or {}, p.get("added") or {}
            c = net.setdefault(cat, Counter())
            for k, v in (m.items() if isinstance(m, dict) else ((json.dumps(x), 1) for x in m)):
                c[str(k).lower()] -= v
            for k, v in (ad.items() if isinstance(ad, dict) else ((json.dumps(x), 1) for x in ad)):
                c[str(k).lower()] += v
    net = {k: {w: v for w, v in c.items() if v} for k, c in net.items()}
    cats = sorted(hard | {k for k, v in net.items() if v})
    return {"decision": "reject" if cats else "accept", "categories": cats, "net": {k: dict(list(v.items())[:10]) for k, v in net.items() if v}}


E2_CAP = 4


def cap_low_priority(sent_f, cap=E2_CAP):
    """Keep at most `cap` missing-determiner (E2) findings per request, so that adding 'the' does not consume the edit
    (measured: E2 fired on most sentences and the editing model spent much of its change list on added determiners)."""
    out, n = [], 0
    for f in sent_f:
        if f["rule"] == "E2" or "missing determiner" in f["cause"]:
            n += 1
            if n > cap:
                continue
        out.append(f)
    return out
