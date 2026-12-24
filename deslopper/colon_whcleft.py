"""Repaired colon-role and wh-cleft classification (v7cw).

Development code. Agent-written rules, validated only against agent review labels.

Background: the v6pd measurement `colon_before_clause_per100` counted any colon followed by
a verb or auxiliary in the same sentence, so line labels ("Step 1: Mix the flour"),
headings, definitions and question formatting ("Q: What is ...?") were counted as clause
relations. `wh_cleft_per_sentence` counted any sentence starting with what/where/why whose
root lemma is "be", so questions ("What is the capital of France?"), the discourse marker
"What's more", labels and free relatives ("What he said was true") were counted as clefts.

This module classifies each colon and each wh-initial sentence into one role. Each function
takes a spaCy Doc (or Span for sentences) and works on any spaCy English model with a
dependency parser. The legacy decisions are reproduced exactly by `legacy_colon_is_clause`
and `legacy_is_wh_cleft` so old and new values can be reported side by side.
"""

COLON_ROLES = ("clause_relation", "list_intro", "label", "heading", "definition",
               "question_format", "numeric_or_symbolic", "other")

WH_ROLES = ("true_wh_cleft", "question", "discourse_marker", "label", "free_relative",
            "other")

WH_WORDS = {"what", "where", "why", "how", "who", "when", "whatever"}
LEGACY_WH = {"what", "where", "why"}
# Sentence-initial "What's more / What is more / What's worse ..." are discourse markers.
WH_MARKER_SECOND = {"more", "worse", "better", "else", "next"}
COPULA_FORMS = {"is", "was", "are", "were", "'s", "\u2019s", "be"}
import re
ENUM_RE = re.compile(r"\(\s*(?:[ivx]+|[a-h]|\d+)\s*\)|(?:^|\s)(?:\d+|[ivx]+)\)\s|\bfirst(?:ly)?\b", re.I)
# A true wh-cleft needs the wh-clause to be the subject of the copula; "when" is excluded.
CLEFT_WH = {"what", "where", "why", "how", "whatever"}
QUESTION_LABELS = {"q", "question", "a", "answer", "query", "prompt", "faq"}


def _is_finite_verb(t):
    if t.pos_ not in {"VERB", "AUX"}:
        return False
    vf = t.morph.get("VerbForm") if hasattr(t, "morph") else []
    if vf:
        return "Fin" in vf
    return t.tag_ in {"VBD", "VBP", "VBZ", "MD"}


def _words(span):
    return [t for t in span if not t.is_space and not t.is_punct]


def _line_bounds(doc, char_idx):
    text = doc.text
    start = text.rfind("\n", 0, char_idx) + 1
    end = text.find("\n", char_idx)
    if end == -1:
        end = len(text)
    return start, end


def _tokens_in(doc, c0, c1):
    return [t for t in doc if t.idx >= c0 and t.idx + len(t.text) <= c1]


def legacy_colon_is_clause(doc, t):
    """Exact v6pd rule: returns 'list', 'clause' or None for one ':' token."""
    rest = doc[t.i + 1: t.sent.end]
    if sum(1 for r in rest if r.text in {",", ";"}) >= 2:
        return "list"
    if any(r.pos_ in {"VERB", "AUX"} for r in rest):
        return "clause"
    return None


def _has_clause(toks):
    """An independent clause: a finite verb plus a subject, or a finite verb that is a root."""
    # verbs inside relative or adnominal clauses do not make the span a clause
    fin = [t for t in toks if _is_finite_verb(t) and
           t.dep_ not in {"relcl", "acl", "acl:relcl"}]
    if not fin:
        return False
    ids = {t.i for t in toks}
    for v in fin:
        if any(c.dep_ in {"nsubj", "nsubjpass", "nsubj:pass", "expl", "csubj"} and c.i in ids
               for c in v.children):
            return True
        if v.head.i in ids and v.head is not v and \
                any(c.dep_ in {"nsubj", "nsubjpass", "nsubj:pass", "expl"} and c.i in ids
                    for c in v.head.children):
            return True
    return False


def classify_colon(doc, t):
    """Return one role from COLON_ROLES for the ':' token t."""
    text = doc.text
    ls, le = _line_bounds(doc, t.idx)
    left_chars = text[ls:t.idx].strip()
    right_chars = text[t.idx + 1:le].strip()
    # numeric or symbolic: 3:30, 1:2, http://, ratios, emoticons
    prev_c = text[t.idx - 1] if t.idx > 0 else " "
    next_c = text[t.idx + 1] if t.idx + 1 < len(text) else " "
    if (prev_c.isdigit() and next_c.isdigit()) or next_c == "/" or \
            (not prev_c.isspace() and not next_c.isspace() and not prev_c.isalpha()):
        return "numeric_or_symbolic"
    left = [x for x in _tokens_in(doc, ls, t.idx) if not x.is_space]
    right = [x for x in _tokens_in(doc, t.idx + 1, le) if not x.is_space]
    left_w = _words(left)
    right_w = _words(right)
    left_lower = left_chars.lower().strip("*#-_ \t>")
    # question formatting: Q:/Question:/Answer: labels, or a question on either side
    if left_lower in QUESTION_LABELS or (left_w and len(left_w) <= 2 and
                                         left_w[0].lower_ in QUESTION_LABELS):
        return "question_format"
    if left_chars.endswith("?") or right_chars.endswith("?"):
        return "question_format"
    # heading: colon closes the line (nothing follows on that line)
    if not right_w:
        return "heading"
    # list introduction (inherited rule, restricted to the same line)
    if sum(1 for r in right if r.text in {",", ";"}) >= 2 and not _has_clause(right):
        return "list_intro"
    line_initial = len(left_w) <= 6 and not _has_clause(left)
    if line_initial:
        # short label or term at the start of a line
        if _has_clause(right) or (right_w and right_w[0].tag_ == "VB"):
            return "label"
        return "definition"
    # Round 2: an enumeration after a clause is a list introduction even when its
    # items are clauses (two or more commas/semicolons, or explicit enumerators).
    n_sep = sum(1 for r in right if r.text in {",", ";"})
    enumerated = bool(ENUM_RE.search(text[t.idx + 1:le]))
    # Final analysis pass: comma counting alone mislabeled clause series in
    # paper prose as lists. A separated right side is a list only when most of its segments
    # lack an independent clause.
    if _has_clause(left) and enumerated:
        return "list_intro"
    if _has_clause(left) and n_sep >= 2:
        segs, cur = [], []
        for r in right:
            if r.text in {",", ";"}:
                segs.append(cur); cur = []
            else:
                cur.append(r)
        segs.append(cur)
        segs = [g for g in segs if _words(g)]
        with_clause = sum(1 for g in segs if any(_is_finite_verb(x) and
                                                 x.dep_ not in {"relcl", "acl", "acl:relcl"}
                                                 for x in g))
        if segs and with_clause / len(segs) < 0.5:
            return "list_intro"
    if _has_clause(left) and _has_clause(right):
        return "clause_relation"
    return "other"


def colon_counts(doc):
    counts = {r: 0 for r in COLON_ROLES}
    legacy = {"list": 0, "clause": 0}
    for t in doc:
        if t.text != ":":
            continue
        counts[classify_colon(doc, t)] += 1
        lg = legacy_colon_is_clause(doc, t)
        if lg:
            legacy[lg] += 1
    return counts, legacy


def _root(sent):
    return next((t for t in sent if t.dep_ in {"ROOT", "root"}), None)


def legacy_is_wh_cleft(sent):
    toks = [t for t in sent if not t.is_space and not t.is_punct]
    if not toks:
        return False
    root = _root(sent)
    return toks[0].lower_ in LEGACY_WH and root is not None and root.lemma_ == "be"


def classify_wh_sentence(sent):
    """Return a role from WH_ROLES for a sentence starting with a wh-word, else None."""
    toks = [t for t in sent if not t.is_space and not t.is_punct]
    if not toks or toks[0].lower_ not in WH_WORDS:
        return None
    first = toks[0]
    surface = sent.text.strip()
    second = toks[1] if len(toks) > 1 else None
    third = toks[2] if len(toks) > 2 else None
    # discourse marker: What's more / What is more / What's worse
    if second is not None and second.lower_ in COPULA_FORMS and third is not None and \
            third.lower_ in WH_MARKER_SECOND:
        return "discourse_marker"
    # label: "What: ..." or a colon right after a short wh phrase
    head_chars = surface[:len(first.text) + 25]
    if ":" in head_chars and len([x for x in toks if x.idx < sent.start_char +
                                  head_chars.find(":")]) <= 3:
        return "label"
    if surface.rstrip("*_ )\"'\u201d").endswith("?"):
        return "question"
    # find the main copula: root lemma be, or the cop child of the root
    root = _root(sent)
    if root is None:
        return "other"
    cop = None
    if root.lemma_ == "be":
        cop = root
    else:
        cop = next((c for c in root.children if c.dep_ == "cop"), None)
    if cop is None:
        return "free_relative" if first.lower_ in {"what", "whatever"} else "other"
    between = [x for x in toks if first.i < x.i < cop.i]
    # wh word directly followed by the copula: interrogative word order without '?'
    # ("What is the best way to ...") unless the copula is followed by a clause-final focus
    if not between:
        return "question"
    # subject-auxiliary inversion right after the wh-word: "What does X mean"
    if second is not None and second.pos_ == "AUX" and second.i < cop.i and \
            second.lower_ not in COPULA_FORMS:
        return "question"
    if not any(x.pos_ in {"VERB", "AUX"} for x in between):
        return "other"
    # Round 2: the wh-clause must be the copula's clausal subject. This rejects
    # adverbial "When X is Y, Z is W" sentences, which have the same surface order.
    subj_clause = any(x.dep_ in {"csubj", "csubjpass", "nsubj", "nsubjpass"} and
                      x.head.i in {cop.i, root.i} and x.pos_ in {"VERB", "AUX"}
                      for x in between) or (first.dep_ in {"nsubj", "csubj"} and
                                            first.head.i in {cop.i, root.i})
    if first.lower_ not in CLEFT_WH or not subj_clause:
        return "other"
    # predicational copula with adjective focus = free relative ("What he said was true")
    after = [x for x in toks if x.i > cop.i]
    if after and after[0].pos_ == "ADV" and len(after) > 1:
        after = after[1:]
    if after and after[0].pos_ == "ADJ" and len(after) <= 3:
        return "free_relative"
    return "true_wh_cleft"


def wh_counts(doc):
    counts = {r: 0 for r in WH_ROLES}
    legacy = 0
    for sent in doc.sents:
        r = classify_wh_sentence(sent)
        if r is not None:
            counts[r] += 1
        if legacy_is_wh_cleft(sent):
            legacy += 1
    return counts, legacy
