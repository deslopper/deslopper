#!/usr/bin/env python3
"""Processing-difficulty constructions modeled on arXiv 2610.29162 (Clark, Martin, Mahowald).

This module implements our closest available versions of the paper's eight measures.
It never claims to reproduce the paper exactly. Every difference is listed in
PD_REGISTER and copied into the unified schema successor.

Paper measure (per the  direct audit of Sections 3.1, B.1 to B.3)  ->  our key
  1 object relative clause with relativizer       pd_orc_overt_per1000w
  2 object relative clause without relativizer    pd_orc_reduced_per1000w
  3 denominal verbs (parser candidates + external
    classifier "Jev", proprietary)                 pd_denominal_verb_candidate_per1000w
  4 inanimate subject with animate verb (same
    external classifier)                           pd_inanimate_subj_animate_verb_candidate_per1000w
  5 dependency length, direct standardization over
    five sentence-length bins (Wikipedia weights)  pd_dep_length_std_mean (+ raw, coverage)
  6 stacked noun compounds (3+ nouns)              pd_stacked_noun_compound_per1000w
  7 unattested word pairs per 1,000 pairs          pd_unattested_bigram_per1000pairs
  8 trigram perplexity, modified Kneser-Ney (KenLM) pd_trigram_perplexity_nltk_kn

Design rules
------------
* Functions operate on duck-typed tokens with the spaCy attributes `i`, `text`, `lower_`,
  `lemma_`, `pos_`, `dep_`, `head`, `children`, `is_punct`, `is_alpha`. A sentence is a list
  of tokens. Pure unit tests use small fake tokens; engine tests use spaCy en_core_web_trf
  (ClearNLP dependency labels).
* Lexical judgments (noun-dominance, animacy, animate-taking verbs) are injected callables
  that return True, False, or None (None = backend cannot judge). The default
  implementation uses NLTK WordNet if it is installed. No package, model, or data is downloaded.
* Null contract shared with features_v5: a value is a number or None, and every None gets
  a status `unavailable:<backend>` or `undefined:<reason>`.
"""

import math
from collections import Counter

PD_VERSION = "v6pd-1.0.0"

RELATIVIZERS = {"that", "which", "who", "whom"}
SUBJ_DEPS = {"nsubj", "nsubjpass", "csubj", "csubjpass"}
NOUN_POS = {"NOUN", "PROPN"}
LENGTH_BINS = [(1, 5), (6, 10), (11, 15), (16, 20), (21, 30)]
# The paper weights bins by Wikipedia sentence-length shares. Those shares are not
# available offline, so the default is equal weights. Callers may pass weights estimated
# from a human reference (see bin_weights_from_reference).
EQUAL_BIN_WEIGHTS = [0.2] * 5
PERSONAL_PRONOUNS = {"i", "we", "you", "he", "she", "they", "me", "us", "him", "her",
                     "them", "someone", "somebody", "everyone", "anyone", "people"}
INANIMATE_PRONOUNS = {"it", "this", "that", "these", "those", "which"}
ANIMATE_VERB_LEXNAMES = {"verb.cognition", "verb.communication", "verb.perception",
                         "verb.emotion", "verb.consumption", "verb.social",
                         "verb.competition"}
ANIMATE_NOUN_ROOTS = ("person.n.01", "animal.n.01", "organism.n.01", "social_group.n.01",
                      "people.n.01")


def words(sent):
    return [t for t in sent if not t.is_punct and not getattr(t, "is_space", False)]


def per1000(count, n):
    return 1000.0 * count / n if n else None


# ---------------------------------------------------------------------------
# 1, 2. Object relative clauses
# ---------------------------------------------------------------------------
def object_relatives(sent):
    """Return (overt, reduced) counts of object relative clauses in one sentence.

    A ClearNLP `relcl` verb v is an object relative when it has an overt subject that is
    not a relativizer (so the relativizer is not the subject) and no direct object other
    than a relativizer (so the gap is the object). Overt: a relativizer token precedes v
    inside v's subtree and is not v's subject. Reduced: no relativizer precedes v between
    the modified noun and v.
    """
    overt = reduced = 0
    for v in sent:
        if v.dep_ != "relcl":
            continue
        kids = list(v.children)
        subj = [c for c in kids if c.dep_ in SUBJ_DEPS]
        if not subj or any(c.lower_ in RELATIVIZERS for c in subj):
            continue
        if any(c.dep_ in {"dobj", "obj"} and c.lower_ not in RELATIVIZERS for c in kids):
            continue
        if any(c.dep_ == "auxpass" for c in kids):
            continue
        head_i = v.head.i
        between = [t for t in sent if head_i < t.i < v.i]
        rel = [t for t in between if t.lower_ in RELATIVIZERS and t not in subj]
        if rel:
            overt += 1
        elif not any(t.lower_ in {"where", "when", "why", "whose", "how"} for t in between):
            reduced += 1
    return overt, reduced


# ---------------------------------------------------------------------------
# 6. Stacked noun compounds
# ---------------------------------------------------------------------------
def _compound_nouns(tok):
    n = 0
    for c in tok.children:
        if c.dep_ == "compound" and c.pos_ in NOUN_POS:
            n += 1 + _compound_nouns(c)
    return n


def stacked_noun_compounds(sent, min_nouns=3):
    """Count maximal noun-compound stacks with at least `min_nouns` nouns.

    The stack head is a noun that is not itself a `compound` dependent; its size is one
    plus the number of noun `compound` descendants reached only through `compound` arcs.
    """
    count = 0
    for t in sent:
        if t.pos_ in NOUN_POS and t.dep_ != "compound":
            if 1 + _compound_nouns(t) >= min_nouns:
                count += 1
    return count


# ---------------------------------------------------------------------------
# 5. Dependency length, direct standardization over sentence length
# ---------------------------------------------------------------------------
def sentence_dep_lengths(sent):
    """Mean arc length over arcs whose ends are both non-punctuation; root excluded.

    Positions are re-indexed over non-punctuation tokens so punctuation does not inflate
    distances. Returns (n_words, mean_length or None).
    """
    ws = words(sent)
    pos = {t.i: k for k, t in enumerate(ws)}
    arcs = [abs(pos[t.i] - pos[t.head.i]) for t in ws
            if t.head.i != t.i and t.dep_ != "ROOT" and t.head.i in pos]
    return len(ws), (sum(arcs) / len(arcs) if arcs else None)


def bin_of(n):
    for k, (lo, hi) in enumerate(LENGTH_BINS):
        if lo <= n <= hi:
            return k
    return None


def standardized_dep_length(sents, weights=None):
    """Directly standardized mean dependency length.

    Returns dict with the standardized mean, the raw mean over eligible sentences, the
    share of sentences dropped for exceeding 30 words, and the share of standard weight
    covered by bins present in the text. When some bins are absent, weights are
    renormalized over present bins and the coverage key reports how much weight was used.
    """
    w = weights or EQUAL_BIN_WEIGHTS
    per_bin = [[] for _ in LENGTH_BINS]
    dropped = total = 0
    for s in sents:
        n, m = sentence_dep_lengths(s)
        if n == 0:
            continue
        total += 1
        b = bin_of(n)
        if b is None:
            dropped += 1
            continue
        if m is not None:
            per_bin[b].append(m)
    present = [k for k in range(len(LENGTH_BINS)) if per_bin[k]]
    out = {"pd_dep_length_std_mean": None, "pd_dep_length_raw_mean": None,
           "pd_dep_length_over30_dropped_share": (dropped / total) if total else None,
           "pd_dep_length_bin_weight_coverage": None}
    if not present:
        return out
    cover = sum(w[k] for k in present)
    out["pd_dep_length_bin_weight_coverage"] = cover / sum(w)
    out["pd_dep_length_std_mean"] = sum(
        w[k] * (sum(per_bin[k]) / len(per_bin[k])) for k in present) / cover
    allm = [m for b in per_bin for m in b]
    out["pd_dep_length_raw_mean"] = sum(allm) / len(allm)
    return out


def bin_weights_from_reference(sent_lengths):
    """Bin weights from a list of reference sentence lengths (words)."""
    c = Counter(bin_of(n) for n in sent_lengths)
    tot = sum(v for k, v in c.items() if k is not None)
    if not tot:
        return None
    return [c.get(k, 0) / tot for k in range(len(LENGTH_BINS))]


# ---------------------------------------------------------------------------
# 3, 4. Lexicon-judged candidates (classifier-dependent in the paper)
# ---------------------------------------------------------------------------
class WordNetLexicon:
    """WordNet-based judgments. Each method returns True, False, or None."""

    def __init__(self, wn=None):
        self.wn = wn
        if self.wn is None:
            try:
                from nltk.corpus import wordnet as wn_mod
                wn_mod.ensure_loaded()
                self.wn = wn_mod
            except Exception:
                self.wn = None
        self._animate_roots = None

    @property
    def available(self):
        return self.wn is not None

    def _count(self, lemma, pos):
        tot = 0
        for s in self.wn.synsets(lemma, pos=pos):
            for lem in s.lemmas():
                if lem.name().lower() == lemma:
                    tot += lem.count()
        return tot, len(self.wn.synsets(lemma, pos=pos))

    def is_noun_dominant(self, lemma):
        """True if the lemma is predominantly a noun in WordNet's sense-tagged counts.

        Rule: noun SemCor count >= 2 x verb count with noun count >= 1; when both counts are
        zero, fall back to synset counts (noun synsets >= 2 x verb synsets, >= 1 verb).
        """
        if self.wn is None:
            return None
        lemma = lemma.lower()
        nc, ns = self._count(lemma, "n")
        vc, vs = self._count(lemma, "v")
        if ns == 0 or vs == 0:
            return False
        if nc or vc:
            return nc >= 1 and nc >= 2 * vc
        return ns >= 2 * vs

    def is_animate_noun(self, lemma):
        if self.wn is None:
            return None
        syns = self.wn.synsets(lemma.lower(), pos="n")
        if not syns:
            return None
        if self._animate_roots is None:
            self._animate_roots = {self.wn.synset(r) for r in ANIMATE_NOUN_ROOTS}
        first = syns[0]
        hyp = set(first.closure(lambda s: s.hypernyms() + s.instance_hypernyms()))
        hyp.add(first)
        return bool(hyp & self._animate_roots)

    def is_animate_taking_verb(self, lemma):
        if self.wn is None:
            return None
        syns = self.wn.synsets(lemma.lower(), pos="v")
        if not syns:
            return None
        return syns[0].lexname() in ANIMATE_VERB_LEXNAMES


def denominal_verb_candidates(sent, lex):
    """Main or content verbs (POS VERB, not auxiliaries) whose lemma is noun-dominant."""
    n, unknown = 0, 0
    for t in sent:
        if t.pos_ != "VERB" or t.dep_ in {"aux", "auxpass"}:
            continue
        j = lex.is_noun_dominant(t.lemma_)
        if j is None:
            unknown += 1
        elif j:
            n += 1
    return n, unknown


def inanimate_subject_animate_verb(sent, lex):
    """Active verbs with an inanimate subject and an animate-taking verb sense.

    Subject inanimate: pronoun in INANIMATE_PRONOUNS, a backticked code span, or a noun whose
    first WordNet sense is not under person, animal, organism, or social group. Personal
    pronouns and proper nouns tagged PERSON or ORG by the parser are animate. Passive
    subjects (nsubjpass) are excluded.
    """
    n, unknown = 0, 0
    for t in sent:
        if t.dep_ != "nsubj" or t.head.pos_ != "VERB":
            continue
        v = t.head
        low = t.lower_
        if low in PERSONAL_PRONOUNS:
            continue
        ent = getattr(t, "ent_type_", "")
        if ent in {"PERSON", "ORG", "NORP", "GPE"}:
            continue
        if low in INANIMATE_PRONOUNS or t.text.startswith("`"):
            inanimate = True
        elif t.pos_ in NOUN_POS:
            a = lex.is_animate_noun(t.lemma_)
            inanimate = None if a is None else (not a)
        else:
            continue
        verb_ok = lex.is_animate_taking_verb(v.lemma_)
        if inanimate is None or verb_ok is None:
            unknown += 1
            continue
        if inanimate and verb_ok:
            n += 1
    return n, unknown


# ---------------------------------------------------------------------------
# 7, 8. Reference n-gram measures
# ---------------------------------------------------------------------------
def norm_tokens(sent):
    return [t.lower_ for t in sent if t.is_alpha]


class NgramReference:
    """Bigram counts and an NLTK interpolated Kneser-Ney trigram model on reference text.

    `sentences` is a list of token lists (lowercased alphabetic words). The model is the
    NLTK implementation (fixed discount 0.1), not KenLM modified Kneser-Ney. Words seen
    fewer than `unk_cutoff` times map to <UNK>. The cutoff must be at least 2 so that <UNK>
    has probability mass; with cutoff 1 every unseen word scores minus infinity.
    """

    def __init__(self, sentences, unk_cutoff=2, build_lm=True, label="unnamed"):
        self.label = label
        self.n_sentences = len(sentences)
        self.bigrams = Counter()
        self.n_tokens = 0
        for s in sentences:
            self.n_tokens += len(s)
            self.bigrams.update(zip(s, s[1:]))
        self.lm = None
        self.lm_error = None
        self.unk_cutoff = unk_cutoff
        if build_lm and unk_cutoff < 2:
            raise ValueError("unk_cutoff must be >= 2 so that rare reference words give <UNK> "
                             "probability mass; with cutoff 1 every unseen word scores -inf")
        if build_lm:
            try:
                from nltk.lm import KneserNeyInterpolated, Vocabulary
                from nltk.lm.preprocessing import padded_everygram_pipeline
                train, vocab = padded_everygram_pipeline(3, sentences)
                lm = KneserNeyInterpolated(3)
                lm.fit(train, Vocabulary(vocab, unk_cutoff=unk_cutoff))
                self.lm = lm
            except Exception as exc:  # backend missing or fit failed
                self.lm_error = repr(exc)

    def unattested_rate(self, sents):
        pairs = unseen = 0
        for s in sents:
            toks = norm_tokens(s)
            for bg in zip(toks, toks[1:]):
                pairs += 1
                if bg not in self.bigrams:
                    unseen += 1
        return per1000(unseen, pairs), pairs

    def perplexity(self, sents):
        """Corpus-level trigram perplexity, padded per sentence. None if no LM."""
        if self.lm is None:
            return None, 0
        from nltk.lm.preprocessing import pad_both_ends
        from nltk.util import ngrams
        logs, n = 0.0, 0
        for s in sents:
            toks = norm_tokens(s)
            if not toks:
                continue
            padded = list(pad_both_ends(toks, n=3))
            for g in ngrams(padded, 3):
                lp = self.lm.logscore(g[-1], list(g[:-1]))
                if lp == float("-inf"):
                    self.last_perplexity_reason = ("undefined:zero-probability trigram under the "
                                                   "reference model (no <UNK> mass)")
                    return None, n
                logs += lp
                n += 1
        if n == 0:
            return None, 0
        return 2 ** (-logs / n), n


# ---------------------------------------------------------------------------
# Document-level wrapper
# ---------------------------------------------------------------------------
PD_KEYS = [
    "pd_orc_overt_per1000w", "pd_orc_reduced_per1000w", "pd_orc_overt_share",
    "pd_stacked_noun_compound_per1000w",
    "pd_dep_length_std_mean", "pd_dep_length_raw_mean",
    "pd_dep_length_over30_dropped_share", "pd_dep_length_bin_weight_coverage",
    "pd_denominal_verb_candidate_per1000w",
    "pd_inanimate_subj_animate_verb_candidate_per1000w",
    "pd_unattested_bigram_per1000pairs", "pd_trigram_perplexity_nltk_kn",
]


def processing_difficulty(sents, lex=None, reference=None, bin_weights=None):
    """Compute every PD_KEYS value. Returns (values, status)."""
    vals = {k: None for k in PD_KEYS}
    status = {}
    nw = sum(len(words(s)) for s in sents)
    if nw == 0:
        for k in PD_KEYS:
            status[k] = "undefined:no words"
        return vals, status
    ov = rd = 0
    for s in sents:
        a, b = object_relatives(s)
        ov += a
        rd += b
    vals["pd_orc_overt_per1000w"] = per1000(ov, nw)
    vals["pd_orc_reduced_per1000w"] = per1000(rd, nw)
    vals["pd_orc_overt_share"] = ov / (ov + rd) if ov + rd else None
    if ov + rd == 0:
        status["pd_orc_overt_share"] = "undefined:no object relative clauses"
    vals["pd_stacked_noun_compound_per1000w"] = per1000(
        sum(stacked_noun_compounds(s) for s in sents), nw)
    dl = standardized_dep_length(sents, bin_weights)
    vals.update(dl)
    for k, v in dl.items():
        if v is None:
            status[k] = "undefined:no sentence of 1 to 30 words with a non-root arc"
    if lex is None or not lex.available:
        for k in ["pd_denominal_verb_candidate_per1000w",
                  "pd_inanimate_subj_animate_verb_candidate_per1000w"]:
            status[k] = "unavailable:wordnet"
    else:
        dn = sum(denominal_verb_candidates(s, lex)[0] for s in sents)
        ia = sum(inanimate_subject_animate_verb(s, lex)[0] for s in sents)
        vals["pd_denominal_verb_candidate_per1000w"] = per1000(dn, nw)
        vals["pd_inanimate_subj_animate_verb_candidate_per1000w"] = per1000(ia, nw)
    if reference is None:
        for k in ["pd_unattested_bigram_per1000pairs", "pd_trigram_perplexity_nltk_kn"]:
            status[k] = "unavailable:reference_ngram_model"
    else:
        r, pairs = reference.unattested_rate(sents)
        vals["pd_unattested_bigram_per1000pairs"] = r
        if r is None:
            status["pd_unattested_bigram_per1000pairs"] = "undefined:no word pairs"
        if reference.lm is None:
            status["pd_trigram_perplexity_nltk_kn"] = "unavailable:nltk_lm"
        else:
            reference.last_perplexity_reason = "undefined:no scorable trigram"
            p, _ = reference.perplexity(sents)
            vals["pd_trigram_perplexity_nltk_kn"] = p
            if p is None:
                status["pd_trigram_perplexity_nltk_kn"] = reference.last_perplexity_reason
    for k in PD_KEYS:
        if vals[k] is not None:
            status[k] = "ok"
        status.setdefault(k, "undefined:empty denominator or too little text")
    return vals, status


# ---------------------------------------------------------------------------
# Register: how each key relates to the paper. Copied into the schema successor.
# validation: "fixture_tested_parser_readout" = hand-labeled fixtures only, no corpus
# validation; "candidate" = lexicon or classifier-dependent judgment, not validated.
# ---------------------------------------------------------------------------
PD_REGISTER = {
    "pd_orc_overt_per1000w": dict(
        paper_measure="object relative clause with relativizer (2610.29162 Sec 3.1)",
        definition="object relative clauses introduced by that/which/who/whom per 1,000 words",
        backend="spaCy en_core_web_trf relcl arcs", reliability="direct parser output (rule over parse)",
        validation="fixture_tested_parser_readout", cost="C0",
        caveat="ClearNLP relcl verb with an overt non-relativizer subject and no other direct object; "
               "oblique relatives ('the tool that we rely on') also count; parser accuracy on "
               "technical prose unmeasured"),
    "pd_orc_reduced_per1000w": dict(
        paper_measure="object relative clause without relativizer (2610.29162 Sec 3.1)",
        definition="object relative clauses with no relativizer ('the model we trained') per 1,000 words",
        backend="spaCy en_core_web_trf relcl arcs", reliability="direct parser output (rule over parse)",
        validation="fixture_tested_parser_readout", cost="C0",
        caveat="depends on the parser attaching reduced relatives as relcl; where/when/why relatives excluded"),
    "pd_orc_overt_share": dict(
        paper_measure="derived: relativizer choice",
        definition="overt / (overt + reduced) object relatives; null when none",
        backend="as above", reliability="direct parser output (rule over parse)",
        validation="fixture_tested_parser_readout", cost="C0",
        caveat="very small counts per document; aggregate at corpus level"),
    "pd_stacked_noun_compound_per1000w": dict(
        paper_measure="stacked noun compounds, three or more nouns (2610.29162 Sec 3.1)",
        definition="maximal compound-arc noun stacks with at least 3 nouns per 1,000 words",
        backend="spaCy compound arcs and NOUN/PROPN tags", reliability="direct parser output (rule over parse)",
        validation="fixture_tested_parser_readout", cost="C0",
        caveat="adjectival modifiers not counted; tagger errors on technical nouns propagate"),
    "pd_dep_length_std_mean": dict(
        paper_measure="dependency length, direct standardization over 5 length bins (2610.29162 Sec B.3)",
        definition="mean non-punctuation arc length, averaged within sentence-length bins 1-5, 6-10, "
                   "11-15, 16-20, 21-30 words and combined with fixed bin weights",
        backend="spaCy dependency parse", reliability="direct parser output (standardized)",
        validation="fixture_tested_parser_readout", cost="C0",
        caveat="paper uses Wikipedia bin weights; default here is equal weights unless a reference "
               "supplies weights; absent bins renormalized, see coverage key; sentences over 30 words dropped"),
    "pd_dep_length_raw_mean": dict(
        paper_measure="diagnostic for the standardized measure",
        definition="unstandardized mean of per-sentence mean arc length over sentences of 1 to 30 words",
        backend="spaCy dependency parse", reliability="direct parser output",
        validation="fixture_tested_parser_readout", cost="C0",
        caveat="confounded by sentence length; report only beside the standardized value"),
    "pd_dep_length_over30_dropped_share": dict(
        paper_measure="diagnostic",
        definition="share of sentences longer than 30 words, which the standardization drops",
        backend="spaCy sentences", reliability="direct parser output", validation="fixture_tested_parser_readout",
        cost="C0", caveat="high values mean the standardized mean describes a minority of sentences"),
    "pd_dep_length_bin_weight_coverage": dict(
        paper_measure="diagnostic",
        definition="share of total standard bin weight belonging to bins present in the text",
        backend="arithmetic", reliability="measurement-reliability diagnostic",
        validation="fixture_tested_parser_readout", cost="C0",
        caveat="below 1 means the standardized mean was renormalized over fewer bins"),
    "pd_denominal_verb_candidate_per1000w": dict(
        paper_measure="denominal verbs (2610.29162 Sec 3.1, B.1; paper filters with proprietary classifier Jev 1.13.0)",
        definition="content verbs whose lemma is noun-dominant in WordNet sense counts, per 1,000 words",
        backend="spaCy VERB tags + NLTK WordNet SemCor counts", reliability="heuristic (lexicon judgment)",
        validation="candidate", cost="C1",
        caveat="no in-context classifier; over-counts ordinary noun-verb homographs (e.g. 'report', 'model') "
               "and under-counts novel denominals absent from WordNet; not validated"),
    "pd_inanimate_subj_animate_verb_candidate_per1000w": dict(
        paper_measure="inanimate subject with animate verb (2610.29162 Sec 3.1, B.1; paper filters with Jev)",
        definition="active nsubj arcs whose subject is inanimate (it/this/that, code span, or a noun outside "
                   "WordNet person/animal/organism/social-group) and whose verb's first sense is cognition, "
                   "communication, perception, emotion, consumption, social or competition, per 1,000 words",
        backend="spaCy nsubj + NER + NLTK WordNet", reliability="heuristic (lexicon judgment)",
        validation="candidate", cost="C1",
        caveat="fires on conventional academic metonymy ('the table shows', 'the paper argues'); first-sense "
               "only; no in-context classifier; not validated"),
    "pd_unattested_bigram_per1000pairs": dict(
        paper_measure="unattested word pairs per 1,000 pairs (2610.29162 Sec 3.1, B.2)",
        definition="adjacent lowercase alphabetic word pairs within a sentence that never occur in the "
                   "reference corpus, per 1,000 pairs",
        backend="stdlib Counter over a caller-supplied reference", reliability="corpus statistic",
        validation="fixture_tested_parser_readout", cost="C1",
        caveat="value depends on reference size and genre; the reference must exclude the scored documents; "
               "null without a reference"),
    "pd_trigram_perplexity_nltk_kn": dict(
        paper_measure="trigram perplexity, modified Kneser-Ney via KenLM (2610.29162 Sec 3.1, B.2)",
        definition="corpus-level trigram perplexity of the text under an NLTK interpolated Kneser-Ney model "
                   "fit on the reference corpus, words below the unknown-word cutoff mapped to <UNK>",
        backend="nltk.lm KneserNeyInterpolated (order 3)", reliability="corpus statistic (exploratory)",
        validation="candidate", cost="C1",
        caveat="NLTK interpolated KN with fixed discount 0.1, not KenLM modified KN; slow in pure Python; "
               "unknown-word cutoff must be at least 2, and the value is null when a scored trigram has zero "
               "probability (no <UNK> mass); "
               "comparable only within one reference; null without a reference"),
}

REGISTERED_NOT_IMPLEMENTED = {
    "pd_trigram_perplexity_kenlm_mkn": dict(
        paper_measure="trigram perplexity with KenLM modified Kneser-Ney (exact paper backend)",
        status="not_installed", caveat="KenLM is not in the deployed environment; new packages not allowed this cycle"),
    "pd_denominal_verb_jev_classifier": dict(
        paper_measure="denominal-verb classifier filter (Jev 1.13.0, typesafe.ai)",
        status="unavailable_proprietary", caveat="black-box classifier with no reported error rate in the paper"),
    "pd_inanimate_subject_jev_classifier": dict(
        paper_measure="inanimate-subject classifier filter (Jev 1.13.0, typesafe.ai)",
        status="unavailable_proprietary", caveat="as above"),
    "pd_dep_length_wikipedia_bin_weights": dict(
        paper_measure="Wikipedia sentence-length bin weights for direct standardization",
        status="data_missing", caveat="no offline Wikipedia sentence-length table available; equal or reference-estimated weights used"),
    "paneru_2604_11687_marker_set": dict(
        paper_measure="the 11 linguistic markers of arXiv 2604.11687",
        status="unverified", caveat="marker names were not present in the project's extracts read this cycle; "
                                    "register per marker after a direct read of the paper"),
}
