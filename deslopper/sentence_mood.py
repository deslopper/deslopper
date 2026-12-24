"""Sentence mood: imperative, interrogative, declarative and fragment sentences.

Replaces the always-zero features_v5 `imperative_share`. spaCy English models tag an imperative verb VB with
VerbForm=Inf and never set Mood=Imp, and v5 counted only finite verbs with Mood=Imp, so that key was 0 on every text.
Verified with en_core_web_trf  (10 of 10 known cases).

Rule for one parsed sentence:
  interrogative  the sentence ends with '?';
  imperative     the root is a base-form verb (tag VB) with no subject child and no auxiliary, passive auxiliary or
                 subordinating marker before it ("do", "don't" and "please" do not count as auxiliaries here, so "Do
                 not change the seed." is imperative);
  declarative    any other sentence whose root is a verb or an auxiliary;
  fragment       everything else (no verb root: headings, list items, labels, verbless phrases).
A short declarative is a declarative with at most SHORT_WORDS alphabetic words. A short flat run is a sequence of at
least RUN_MIN consecutive declaratives of at most RUN_WORDS words each: a row of brief, same-shaped statements.
"""
SUBJ = {"nsubj", "nsubjpass", "csubj", "csubjpass", "expl"}
SHORT_WORDS = 6
RUN_WORDS = 8
RUN_MIN = 2
MOODS = ("imperative", "interrogative", "declarative", "fragment")


def sentence_mood(sent):
    toks = [t for t in sent if not t.is_space]
    if toks and toks[-1].text == "?":
        return "interrogative"
    root = sent.root
    if root.tag_ == "VB" and not any(c.dep_ in SUBJ for c in root.children) \
            and not any(c.dep_ in {"aux", "auxpass", "mark"} and c.i < root.i and c.lower_ not in {"do", "don't", "please"}
                        for c in root.children):
        return "imperative"
    if root.pos_ in {"VERB", "AUX"}:
        return "declarative"
    return "fragment"


def sentence_records(doc):
    """[(mood, alphabetic word count, sentence text)] for every sentence of a parsed doc."""
    return [(sentence_mood(s), sum(1 for t in s if t.is_alpha), s.text.strip()) for s in doc.sents if s.text.strip()]


def short_flat_runs(recs, run_words=RUN_WORDS, run_min=RUN_MIN):
    """Index spans [start, end) of runs of at least run_min consecutive declaratives of at most run_words words."""
    out, start = [], None
    for i, r in enumerate(list(recs) + [("end", 10 ** 6, "")]):
        if r[0] == "declarative" and r[1] <= run_words:
            if start is None: start = i
        else:
            if start is not None and i - start >= run_min: out.append((start, i))
            start = None
    return out


def mood_profile(recs):
    """Shares of all sentences, plus short flat runs per 100 sentences. Empty dict when there is no sentence."""
    n = len(recs)
    if not n:
        return {}
    out = {m + "_share": sum(1 for r in recs if r[0] == m) / n for m in MOODS}
    out["short_declarative_share"] = sum(1 for r in recs if r[0] == "declarative" and r[1] <= SHORT_WORDS) / n
    out["short_flat_runs_per100_sentences"] = 100 * len(short_flat_runs(recs)) / n
    return out


def mood_shares(doc):
    """Backward-compatible helper of the  fix: shares of the four moods."""
    p = mood_profile(sentence_records(doc))
    return {m + "_share": p.get(m + "_share", 0.0) for m in MOODS} if p else {}
