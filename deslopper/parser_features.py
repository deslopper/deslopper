#!/usr/bin/env python3
"""Parser-backed linguistic feature engine (v2).

Requires the optional parser tier (spaCy with en_core_web_trf; Stanza, benepar, fastcoref,
pyphen, wordfreq, networkx and NLTK WordNet are used when present). See README.md.

What this adds over the v1 profiler, which used regular expressions only. Each family
below was listed as "not implemented" or "partial" in the earlier dimension inventory:

    dependency structure        real dependency distances, relation distribution, tree
                                depth, delexicalized dependency motifs
    constituency structure      parse depth, branching direction, phrase-type rates
    clause combining            finite and nonfinite clauses, clause types, T-units,
                                embedding depth, parsed sentence-type classification
    voice and agency            passive detection, agentless passive, subject animacy proxy
    noun-phrase complexity      pre- and post-modifiers, stacked modifiers, appositives,
                                prepositional-phrase depth
    -ing categories             replaced with real part-of-speech and dependency labels
                                instead of the v1 regular expressions
    information order           sentence-opening type, existential there, clefts,
                                given and new proxy, end weight
    thematic progression        constant, linear, and new theme via subject chains
    coreference and entities    chains, chain length, pronoun distance, unresolved
                                pronouns, entity-grid transitions and coherence
    lexical cohesion            lemma overlap and WordNet lexical chains
    discourse relations         explicit connectives mapped to the four top-level PDTB
                                senses. Implicit relations are NOT labeled
    modality and negation       epistemic and deontic split, negation scope width,
                                hedge scope
    proposition density        predicate counts, content words per clause
    vocabulary richness        MTLD, HD-D, Yule K, hapax, word-frequency profile
    sound and cadence          syllables, stress pattern entropy, alliteration
    rhythm                     four sequences, not one, with entropy, Lempel-Ziv,
                                permutation entropy, and a Hurst estimate
    linguistic networks        word, part-of-speech, dependency, and entity graphs
    authorship signature       function-word, character n-gram, and part-of-speech
                                n-gram profiles for a Burrows Delta comparison

Every backend is optional. `Engine.status()` reports what loaded, and any feature whose
backend is absent is None rather than 0, so a missing parser can never be read as a
measurement of zero.

Reliability labels are attached in FEATURE_RELIABILITY at the bottom. A feature marked
"proxy" is a rule over parser output, not a validated annotation.
"""

import math
import re
import statistics
from collections import Counter, defaultdict

# ---------------------------------------------------------------------------
# Inventories
# ---------------------------------------------------------------------------

# Explicit connectives mapped to the four top-level PDTB 3 senses. Explicit only:
# implicit relation labeling needs a trained model and is deliberately absent.
PDTB_CONNECTIVES = {
    "temporal": ["before", "after", "then", "meanwhile", "subsequently", "previously",
                 "later", "earlier", "simultaneously", "once", "until", "when",
                 "as soon as", "thereafter", "in the meantime"],
    "contingency": ["because", "since", "therefore", "thus", "hence", "consequently",
                    "as a result", "so that", "if", "unless", "provided that",
                    "in order to", "for this reason", "accordingly", "otherwise",
                    "on condition that", "because of this"],
    "comparison": ["however", "but", "although", "though", "whereas", "while",
                   "nevertheless", "nonetheless", "by contrast", "in contrast",
                   "on the other hand", "conversely", "yet", "still", "even so",
                   "despite this", "in spite of this", "rather", "instead"],
    "expansion": ["moreover", "furthermore", "in addition", "additionally", "also",
                  "for example", "for instance", "in particular", "specifically",
                  "that is", "in other words", "namely", "similarly", "likewise",
                  "in fact", "indeed", "overall", "in summary", "in conclusion",
                  "more precisely", "to be specific"],
}

EPISTEMIC_MODALS = {"may", "might", "could", "would", "should", "can", "will"}
DEONTIC_MODALS = {"must", "shall", "should", "ought"}

HEDGE_LEMMAS = {"perhaps", "possibly", "probably", "apparently", "arguably", "roughly",
                "generally", "often", "sometimes", "typically", "usually", "relatively",
                "somewhat", "likely", "unlikely", "suggest", "indicate", "appear",
                "seem", "tend", "approximately", "largely", "partly", "presumably",
                "potentially", "broadly", "mostly", "occasionally"}

BOOSTER_LEMMAS = {"clearly", "obviously", "certainly", "definitely", "undoubtedly",
                  "crucially", "importantly", "fundamentally", "truly", "undeniably",
                  "always", "never", "essentially", "inherently", "genuinely",
                  "remarkably", "strikingly", "dramatically", "vastly", "profoundly"}

CLAIM_VERBS = {"show", "demonstrate", "suggest", "indicate", "find", "argue", "propose",
               "establish", "confirm", "reveal", "imply", "conclude", "observe",
               "report", "prove", "highlight"}

REPORTING_VERBS = {"say", "state", "claim", "note", "write", "assert", "contend",
                   "maintain", "observe", "report"}

# Closed-class words used for the authorship signature. Function words are the standard
# authorship feature because they are content independent.
FUNCTION_WORDS = """a about above after again against all am an and any are as at be
because been before being below between both but by can cannot could did do does doing
down during each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself me more most my myself no nor not of off
on once only or other otherwise our ours ourselves out over own same she should so some
such than that the their theirs them themselves then there these they this those through
to too under until up very was we were what when where which while who whom why will
with would you your yours yourself yourselves""".split()

CLAUSE_DEPS = {"advcl", "acl", "acl:relcl", "relcl", "ccomp", "xcomp", "csubj",
               "csubjpass", "csubj:pass", "conj"}
FINITE_TAGS = {"VBD", "VBP", "VBZ", "MD"}


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------
def rate(n, d, scale=1.0):
    return None if not d else (n / d) * scale


def safe_mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


def safe_sd(xs):
    xs = [x for x in xs if x is not None]
    return statistics.pstdev(xs) if len(xs) > 1 else None


def shannon(seq):
    if not seq:
        return None
    c = Counter(seq)
    n = len(seq)
    return -sum((v / n) * math.log2(v / n) for v in c.values())


def lz_complexity(seq):
    """Lempel-Ziv complexity of a sequence discretized about its median."""
    if len(seq) < 4:
        return None
    med = statistics.median(seq)
    s = "".join("1" if v > med else "0" for v in seq)
    seen, i, c = set(), 0, 0
    while i < len(s):
        j = i + 1
        while j <= len(s) and s[i:j] in seen:
            j += 1
        seen.add(s[i:j])
        c += 1
        i = j
    return c / len(s)


def permutation_entropy(seq, order=3):
    """Bandt and Pompe permutation entropy, normalized to 0 to 1."""
    if len(seq) < order + 1:
        return None
    patterns = Counter()
    for i in range(len(seq) - order + 1):
        window = seq[i:i + order]
        patterns[tuple(sorted(range(order), key=lambda k: window[k]))] += 1
    total = sum(patterns.values())
    if total <= 1:
        return None
    h = -sum((v / total) * math.log2(v / total) for v in patterns.values())
    return h / math.log2(math.factorial(order))


def hurst_dfa(seq):
    """Detrended fluctuation analysis exponent. Needs a reasonably long sequence."""
    n = len(seq)
    if n < 16:
        return None
    mean = statistics.mean(seq)
    walk, acc = [], 0.0
    for v in seq:
        acc += v - mean
        walk.append(acc)
    scales, flucts = [], []
    scale = 4
    while scale <= n // 4:
        segs = [walk[i:i + scale] for i in range(0, n - scale + 1, scale)]
        rms = []
        for seg in segs:
            if len(seg) < scale:
                continue
            xs = list(range(len(seg)))
            xm, ym = statistics.mean(xs), statistics.mean(seg)
            den = sum((x - xm) ** 2 for x in xs)
            if den == 0:
                continue
            slope = sum((x - xm) * (y - ym) for x, y in zip(xs, seg)) / den
            inter = ym - slope * xm
            resid = [y - (slope * x + inter) for x, y in zip(xs, seg)]
            rms.append(math.sqrt(sum(r * r for r in resid) / len(resid)))
        if rms:
            mean_rms = statistics.mean(rms)
            if mean_rms > 0:
                scales.append(math.log(scale))
                flucts.append(math.log(mean_rms))
        scale *= 2
    if len(scales) < 3:
        return None
    xm, ym = statistics.mean(scales), statistics.mean(flucts)
    den = sum((x - xm) ** 2 for x in scales)
    if den == 0:
        return None
    return sum((x - xm) * (y - ym) for x, y in zip(scales, flucts)) / den


def sequence_stats(seq, prefix):
    """Full descriptive plus complexity statistics for one sequence."""
    out = {}
    seq = [float(v) for v in seq if v is not None]
    if len(seq) < 2:
        for suffix in ("mean", "sd", "cv", "burstiness", "lag1", "entropy", "lz",
                       "perm_entropy", "hurst"):
            out[f"{prefix}_{suffix}"] = None
        return out
    mean = statistics.mean(seq)
    sd = statistics.pstdev(seq)
    out[f"{prefix}_mean"] = mean
    out[f"{prefix}_sd"] = sd
    out[f"{prefix}_cv"] = sd / mean if mean else None
    out[f"{prefix}_burstiness"] = (sd - mean) / (sd + mean) if (sd + mean) else None
    if len(seq) >= 4:
        den = sum((v - mean) ** 2 for v in seq)
        out[f"{prefix}_lag1"] = (sum((seq[i] - mean) * (seq[i - 1] - mean)
                                     for i in range(1, len(seq))) / den) if den else None
    else:
        out[f"{prefix}_lag1"] = None
    out[f"{prefix}_entropy"] = shannon([round(v) for v in seq])
    out[f"{prefix}_lz"] = lz_complexity(seq)
    out[f"{prefix}_perm_entropy"] = permutation_entropy(seq)
    out[f"{prefix}_hurst"] = hurst_dfa(seq)
    return out


def mtld(lemmas, threshold=0.72):
    """Measure of Textual Lexical Diversity, length robust unlike a type-token ratio."""
    if len(lemmas) < 10:
        return None

    def one_pass(seq):
        factors, types, tokens = 0, set(), 0
        for w in seq:
            tokens += 1
            types.add(w)
            if tokens and (len(types) / tokens) <= threshold:
                factors += 1
                types, tokens = set(), 0
        if tokens:
            ttr = len(types) / tokens
            factors += (1 - ttr) / (1 - threshold) if threshold != 1 else 0
        return len(seq) / factors if factors else None

    a = one_pass(lemmas)
    b = one_pass(list(reversed(lemmas)))
    vals = [v for v in (a, b) if v]
    return statistics.mean(vals) if vals else None


def hdd(lemmas, sample=42):
    """HD-D: expected type-token ratio for a random sample, via the hypergeometric mean."""
    n = len(lemmas)
    if n < sample:
        return None
    counts = Counter(lemmas)
    total = 0.0
    for _, c in counts.items():
        # probability the type appears in a random sample of the given size
        miss = 1.0
        for k in range(sample):
            denom = n - k
            if denom <= 0:
                miss = 0.0
                break
            miss *= max(0.0, (n - c - k)) / denom
        total += (1.0 - miss)
    return total / sample


def yule_k(lemmas):
    if not lemmas:
        return None
    counts = Counter(lemmas)
    freq_of_freq = Counter(counts.values())
    n = len(lemmas)
    s = sum(m * m * v for m, v in freq_of_freq.items())
    return 1e4 * (s - n) / (n * n) if n else None


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
class Engine:
    """Loads the parsers once, then profiles many texts."""

    def __init__(self, spacy_model="en_core_web_trf", use_gpu=True, want_stanza=True,
                 want_benepar=True, want_coref=True, want_wordnet=True,
                 want_phonetics=True, want_wordfreq=True, want_networks=True):
        self.backends = {}
        self.errors = {}
        self.nlp = None
        self.stanza_pipe = None
        self.coref = None
        self.wordnet = None
        self.cmudict = None
        self.pyphen = None
        self.wordfreq = None
        self.nx = None
        self.spacy_model_name = spacy_model

        if use_gpu:
            try:
                import spacy
                self.backends["gpu"] = spacy.prefer_gpu()
            except Exception as exc:
                self.errors["gpu"] = repr(exc)

        try:
            import spacy
            self.nlp = spacy.load(spacy_model)
            self.backends["spacy"] = spacy.__version__
            self.backends["spacy_model"] = spacy_model
        except Exception as exc:
            self.errors["spacy"] = repr(exc)

        if want_benepar:
            # benepar must NOT go into the main pipeline. Its retokenizer raises
            # StopIteration on any sentence longer than the 512-token limit of its
            # encoder, and as a pipeline component that failure destroys every other
            # feature for the document. Measured on the technical corpus: 29 of 40
            # documents lost all features that way. It runs here as a separate
            # pipeline, per sentence, with a length filter and reported coverage.
            try:
                import benepar  # noqa: F401
                import spacy
                self.const_nlp = spacy.blank("en")
                self.const_nlp.add_pipe("sentencizer")
                self.const_nlp.add_pipe("benepar", config={"model": "benepar_en3"})
                self.backends["benepar"] = "benepar_en3 (separate pipeline)"
            except Exception as exc:
                self.const_nlp = None
                self.errors["benepar"] = repr(exc)

        if want_stanza:
            try:
                import stanza
                self.stanza_pipe = stanza.Pipeline(
                    lang="en", processors="tokenize,pos,lemma,depparse",
                    use_gpu=use_gpu, download_method=None, verbose=False)
                self.backends["stanza"] = stanza.__version__
            except Exception as exc:
                self.errors["stanza"] = repr(exc)

        if want_coref:
            try:
                from fastcoref import FCoref
                import torch
                device = "cuda:0" if use_gpu and torch.cuda.is_available() else "cpu"
                self.coref = FCoref(device=device)
                self.backends["coref"] = "fastcoref"
            except Exception as exc:
                self.errors["coref"] = repr(exc)

        if want_wordnet:
            try:
                from nltk.corpus import wordnet
                wordnet.synsets("test")
                self.wordnet = wordnet
                self.backends["wordnet"] = "nltk"
            except Exception as exc:
                self.errors["wordnet"] = repr(exc)

        if want_phonetics:
            try:
                from nltk.corpus import cmudict
                self.cmudict = cmudict.dict()
                self.backends["cmudict"] = len(self.cmudict)
            except Exception as exc:
                self.errors["cmudict"] = repr(exc)
            try:
                import pyphen
                self.pyphen = pyphen.Pyphen(lang="en_US")
                self.backends["pyphen"] = "en_US"
            except Exception as exc:
                self.errors["pyphen"] = repr(exc)

        if want_wordfreq:
            try:
                from wordfreq import zipf_frequency
                self.wordfreq = zipf_frequency
                self.backends["wordfreq"] = "zipf"
            except Exception as exc:
                self.errors["wordfreq"] = repr(exc)

        if want_networks:
            try:
                import networkx
                self.nx = networkx
                self.backends["networkx"] = networkx.__version__
            except Exception as exc:
                self.errors["networkx"] = repr(exc)

    def status(self):
        return {"loaded": dict(self.backends), "failed": dict(self.errors)}

    # -- public ------------------------------------------------------------
    def profile(self, text):
        return next(iter(self.profile_many([text])))

    def profile_many(self, texts, batch_size=8, max_chars=400000):
        """Yield one feature dict per input text.

        A document that raises yields {"_error": ...} rather than killing the run.
        benepar in particular raises on a sentence longer than its position limit, and
        it sits inside the spaCy pipeline, so one long sentence would otherwise take
        the whole batch down. Documents are processed one at a time when a batch fails,
        so a single bad document costs only itself.

        `max_chars` is a guard against a runaway input, not a working limit. It defaults
        high enough for a whole paper, and any document it does cut records
        `_truncated_chars` so the loss is visible rather than silent.
        """
        if self.nlp is None:
            raise RuntimeError("spaCy did not load; see Engine.status()")
        originals = [len(t or "") for t in texts]
        texts = [(t or "")[:max_chars] for t in texts]
        for start in range(0, len(texts), batch_size):
            chunk = texts[start:start + batch_size]
            chunk_orig = originals[start:start + batch_size]
            try:
                docs = list(self.nlp.pipe(chunk, batch_size=batch_size))
            except Exception:
                docs = []
                for one in chunk:
                    try:
                        docs.append(self.nlp(one))
                    except Exception as exc:
                        docs.append(("__error__", repr(exc)[:300]))
            for text, doc, orig_len in zip(chunk, docs, chunk_orig):
                if isinstance(doc, tuple):
                    yield {"_error": doc[1]}
                    continue
                try:
                    feats = self._features_for(text, doc)
                    if orig_len > len(text):
                        feats["_truncated_chars"] = orig_len - len(text)
                    yield feats
                except Exception as exc:
                    yield {"_error": repr(exc)[:300]}

    def _features_for(self, text, doc):
        feats = {}
        feats.update(self._basic(doc))
        feats.update(self._pos(doc))
        feats.update(self._dependency(doc))
        feats.update(self._clauses(doc))
        feats.update(self._voice(doc))
        feats.update(self._noun_phrases(doc))
        feats.update(self._ing(doc))
        feats.update(self._information_order(doc))
        feats.update(self._thematic(doc))
        feats.update(self._cohesion(doc))
        feats.update(self._discourse(doc))
        feats.update(self._modality(doc))
        feats.update(self._argument(doc))
        feats.update(self._density(doc))
        feats.update(self._richness(doc))
        feats.update(self._constituency(doc))
        feats.update(self._cadence(doc))
        feats.update(self._rhythm(doc))
        feats.update(self._networks(doc))
        feats.update(self._authorship(doc))
        feats.update(self._coreference(text, doc))
        feats.update(self._stanza_agreement(text, feats))
        return feats

    # -- feature families --------------------------------------------------
    def _words(self, doc):
        return [t for t in doc if t.is_alpha]

    def _basic(self, doc):
        sents = list(doc.sents)
        words = self._words(doc)
        lens = [len([t for t in s if t.is_alpha]) for s in sents]
        lens = [n for n in lens if n]
        return {
            "n_tokens": len(words),
            "n_sentences": len(sents),
            "n_paragraphs": len([p for p in doc.text.split("\n\n") if p.strip()]),
            "words_per_sentence_mean": safe_mean(lens),
            "content_word_share": rate(sum(1 for t in words
                                           if t.pos_ in {"NOUN", "PROPN", "VERB",
                                                         "ADJ", "ADV", "NUM"}),
                                       len(words)),
        }

    def _pos(self, doc):
        words = self._words(doc)
        n = len(words)
        counts = Counter(t.pos_ for t in words)
        out = {}
        for tag in ["NOUN", "PROPN", "VERB", "AUX", "ADJ", "ADV", "PRON", "DET",
                    "ADP", "CCONJ", "SCONJ", "PART", "NUM", "INTJ"]:
            out[f"pos_{tag.lower()}_per100"] = rate(counts.get(tag, 0), n, 100)
        out["noun_to_verb_ratio"] = rate(counts.get("NOUN", 0) + counts.get("PROPN", 0),
                                        counts.get("VERB", 0) + counts.get("AUX", 0))
        trigrams = [tuple(t.pos_ for t in words[i:i + 3]) for i in range(len(words) - 2)]
        out["pos_trigram_entropy"] = shannon(trigrams)
        if trigrams:
            top = Counter(trigrams).most_common(1)[0][1]
            out["pos_trigram_top_share"] = top / len(trigrams)
            out["pos_trigram_repeat_rate"] = sum(v for v in Counter(trigrams).values()
                                                 if v > 1) / len(trigrams)
        else:
            out["pos_trigram_top_share"] = None
            out["pos_trigram_repeat_rate"] = None
        return out

    def _dependency(self, doc):
        words = self._words(doc)
        dists, depths, rels, directions = [], [], Counter(), []
        for t in words:
            if t.head.i != t.i:
                dists.append(abs(t.head.i - t.i))
                directions.append(1 if t.head.i > t.i else 0)
            rels[t.dep_] += 1
            depth, node, guard = 0, t, 0
            while node.head.i != node.i and guard < 60:
                node = node.head
                depth += 1
                guard += 1
            depths.append(depth)
        out = {
            "dep_distance_mean": safe_mean(dists),
            "dep_distance_sd": safe_sd(dists),
            "dep_distance_max": max(dists) if dists else None,
            "dep_head_final_share": safe_mean(directions),
            "dep_tree_depth_mean": safe_mean(depths),
            "dep_tree_depth_max": max(depths) if depths else None,
        }
        n = len(words)
        for rel in ["nsubj", "obj", "dobj", "amod", "compound", "prep", "pobj", "conj",
                    "cc", "advmod", "aux", "mark", "acl", "advcl", "ccomp", "xcomp",
                    "appos", "nmod", "case", "relcl"]:
            out[f"dep_{rel}_per100"] = rate(rels.get(rel, 0), n, 100)
        motifs = [f"{t.dep_}<{t.head.dep_}" for t in words if t.head.i != t.i]
        out["dep_motif_entropy"] = shannon(motifs)
        out["dep_relation_entropy"] = shannon([t.dep_ for t in words])
        return out

    def _clause_heads(self, sent):
        return [t for t in sent if t.pos_ in {"VERB", "AUX"} and
                (t.dep_ in CLAUSE_DEPS or t.dep_ in {"ROOT", "root"})]

    def _clauses(self, doc):
        sents = list(doc.sents)
        per_sent_clauses, embed_depths, types = [], [], Counter()
        finite, nonfinite = 0, 0
        clause_kinds = Counter()
        t_units = 0
        for sent in sents:
            heads = self._clause_heads(sent)
            per_sent_clauses.append(len(heads))
            for h in heads:
                is_finite = (h.tag_ in FINITE_TAGS or
                             any(c.tag_ in FINITE_TAGS for c in h.children
                                 if c.dep_ in {"aux", "auxpass", "aux:pass"}))
                if is_finite:
                    finite += 1
                else:
                    nonfinite += 1
                if h.dep_ in {"relcl", "acl:relcl"}:
                    clause_kinds["relative"] += 1
                elif h.dep_ == "acl":
                    clause_kinds["participial_or_complement_of_noun"] += 1
                elif h.dep_ == "advcl":
                    clause_kinds["adverbial"] += 1
                elif h.dep_ in {"ccomp", "xcomp"}:
                    clause_kinds["complement"] += 1
                elif h.dep_ in {"csubj", "csubjpass", "csubj:pass"}:
                    clause_kinds["clausal_subject"] += 1
                elif h.dep_ == "conj":
                    clause_kinds["coordinate"] += 1
                else:
                    clause_kinds["main"] += 1
            root = next((t for t in sent if t.dep_ in {"ROOT", "root"}), None)
            if root is not None and root.pos_ in {"VERB", "AUX"}:
                t_units += 1
            depth = 0
            for h in heads:
                d, node, guard = 0, h, 0
                while node.head.i != node.i and guard < 60:
                    if node.dep_ in CLAUSE_DEPS:
                        d += 1
                    node = node.head
                    guard += 1
                depth = max(depth, d)
            embed_depths.append(depth)
            n_coord = sum(1 for t in sent if t.dep_ == "conj" and t.pos_ in {"VERB", "AUX"})
            n_sub = sum(1 for t in sent if t.dep_ in {"advcl", "ccomp", "xcomp", "acl",
                                                     "relcl", "acl:relcl", "csubj"})
            has_verb = any(t.pos_ in {"VERB", "AUX"} for t in sent)
            if not has_verb:
                types["fragment"] += 1
            elif n_coord and n_sub:
                types["compound_complex"] += 1
            elif n_coord:
                types["compound"] += 1
            elif n_sub:
                types["complex"] += 1
            else:
                types["simple"] += 1
        ns = len(sents)
        total_clauses = finite + nonfinite
        out = {
            "clauses_per_sentence": safe_mean(per_sent_clauses),
            "clauses_per_t_unit": rate(total_clauses, t_units),
            "finite_clause_share": rate(finite, total_clauses),
            "nonfinite_clause_share": rate(nonfinite, total_clauses),
            "clause_embedding_depth_mean": safe_mean(embed_depths),
            "clause_embedding_depth_max": max(embed_depths) if embed_depths else None,
        }
        for kind in ["relative", "adverbial", "complement", "coordinate",
                     "clausal_subject", "participial_or_complement_of_noun"]:
            out[f"clause_{kind}_per_sentence"] = rate(clause_kinds.get(kind, 0), ns)
        for kind in ["simple", "compound", "complex", "compound_complex", "fragment"]:
            out[f"sentence_type_{kind}_share"] = rate(types.get(kind, 0), ns)
        return out

    def _voice(self, doc):
        sents = list(doc.sents)
        passive, agentive_passive, total_pred = 0, 0, 0
        first_person_subj, inanimate_subj, subj_total = 0, 0, 0
        for t in doc:
            if t.dep_ in {"nsubjpass", "nsubj:pass"} or t.dep_ in {"auxpass", "aux:pass"}:
                if t.dep_ in {"nsubjpass", "nsubj:pass"}:
                    passive += 1
                    head = t.head
                    if any(c.dep_ in {"agent", "obl:agent"} or
                           (c.lower_ == "by" and c.dep_ in {"prep", "case"})
                           for c in head.children):
                        agentive_passive += 1
            if t.pos_ in {"VERB"} and t.dep_ in {"ROOT", "root", "conj", "advcl",
                                                 "ccomp", "xcomp", "acl", "relcl"}:
                total_pred += 1
            if t.dep_ in {"nsubj", "nsubjpass", "nsubj:pass"}:
                subj_total += 1
                if t.lower_ in {"i", "we", "us", "me"}:
                    first_person_subj += 1
                if t.pos_ in {"NOUN", "PROPN"} and t.ent_type_ not in {"PERSON", "ORG",
                                                                       "NORP"}:
                    inanimate_subj += 1
        return {
            "passive_per_sentence": rate(passive, len(sents)),
            "passive_share_of_predicates": rate(passive, total_pred),
            "agentless_passive_share": (rate(passive - agentive_passive, passive)
                                        if passive else None),
            "first_person_subject_share": rate(first_person_subj, subj_total),
            "inanimate_subject_share": rate(inanimate_subj, subj_total),
        }

    def _noun_phrases(self, doc):
        chunks = list(doc.noun_chunks)
        if not chunks:
            return {k: None for k in
                    ["np_length_mean", "np_premodifiers_mean", "np_postmodifier_share",
                     "np_stacked_modifier_share", "np_appositive_per100",
                     "pp_chain_depth_mean", "np_relative_clause_share"]}
        lengths, pre, post, stacked, rel = [], [], 0, 0, 0
        for ch in chunks:
            lengths.append(len(ch))
            head = ch.root
            npre = sum(1 for t in ch if t.i < head.i and
                       t.dep_ in {"amod", "compound", "nmod", "nummod"})
            pre.append(npre)
            if npre >= 3:
                stacked += 1
            if any(c.dep_ in {"prep", "case", "nmod", "acl", "relcl", "acl:relcl"}
                   for c in head.children):
                post += 1
            if any(c.dep_ in {"relcl", "acl:relcl"} for c in head.children):
                rel += 1
        pp_depths = []
        for t in doc:
            if t.dep_ in {"prep", "case"}:
                d, node, guard = 0, t, 0
                while node.head.i != node.i and guard < 30:
                    if node.dep_ in {"prep", "case", "pobj", "nmod"}:
                        d += 1
                    node = node.head
                    guard += 1
                pp_depths.append(d)
        words = self._words(doc)
        return {
            "np_length_mean": safe_mean(lengths),
            "np_premodifiers_mean": safe_mean(pre),
            "np_postmodifier_share": rate(post, len(chunks)),
            "np_stacked_modifier_share": rate(stacked, len(chunks)),
            "np_relative_clause_share": rate(rel, len(chunks)),
            "np_appositive_per100": rate(sum(1 for t in doc if t.dep_ == "appos"),
                                         len(words), 100),
            "pp_chain_depth_mean": safe_mean(pp_depths),
        }

    def _ing(self, doc):
        """Replaces the v1 regular-expression categories with parsed labels."""
        words = self._words(doc)
        n = len(words)
        cats = Counter()
        trailing_after_comma = 0
        for t in doc:
            if t.tag_ != "VBG":
                continue
            aux = [c for c in t.children if c.dep_ in {"aux", "auxpass", "aux:pass"}]
            if any(c.lemma_ == "be" for c in aux):
                cats["progressive"] += 1
            elif t.dep_ in {"nsubj", "nsubjpass", "nsubj:pass", "dobj", "obj", "pobj",
                            "csubj", "attr", "conj"} and t.head.pos_ != "AUX":
                cats["nominal_gerund"] += 1
            elif t.dep_ == "amod":
                cats["premodifier"] += 1
            elif t.dep_ == "acl":
                cats["reduced_relative"] += 1
            elif t.dep_ == "advcl":
                cats["adverbial_adjunct"] += 1
                # the "..., highlighting X" pattern: a comma immediately before the
                # leftmost token of the adverbial clause
                span_start = min([c.i for c in t.subtree], default=t.i)
                if span_start > 0 and doc[span_start - 1].text == ",":
                    trailing_after_comma += 1
            elif t.dep_ in {"pcomp", "xcomp", "ccomp"}:
                cats["complement"] += 1
            else:
                cats["other"] += 1
        out = {f"ing_{k}_per100": rate(cats.get(k, 0), n, 100) for k in
               ["progressive", "nominal_gerund", "premodifier", "reduced_relative",
                "adverbial_adjunct", "complement", "other"]}
        out["ing_trailing_comma_adjunct_per100"] = rate(trailing_after_comma, n, 100)
        out["ing_total_per100"] = rate(sum(cats.values()), n, 100)
        return out

    def _information_order(self, doc):
        sents = list(doc.sents)
        opens = Counter()
        from .colon_whcleft import classify_wh_sentence, legacy_is_wh_cleft, WH_ROLES
        existential, it_cleft, wh_cleft = 0, 0, 0
        wh_legacy = 0
        wh_roles = {r: 0 for r in WH_ROLES}
        end_weights, given_first = [], 0
        seen_lemmas = set()
        for sent_index, sent in enumerate(sents):
            toks = [t for t in sent if not t.is_space and not t.is_punct]
            if not toks:
                continue
            first = toks[0]
            root = next((t for t in sent if t.dep_ in {"ROOT", "root"}), None)
            if first.lower_ in {"there"} and first.dep_ in {"expl"}:
                opens["existential"] += 1
                existential += 1
            elif first.dep_ in {"nsubj", "nsubjpass", "nsubj:pass"}:
                opens["subject"] += 1
            elif first.pos_ == "ADP" or first.dep_ in {"prep", "case"}:
                opens["prepositional"] += 1
            elif first.pos_ in {"ADV"} or first.dep_ == "advmod":
                opens["adverbial"] += 1
            elif first.tag_ == "VBG":
                opens["participial"] += 1
            elif first.dep_ == "mark" or first.pos_ == "SCONJ":
                opens["subordinate"] += 1
            elif first.pos_ == "CCONJ":
                opens["coordinator"] += 1
            else:
                opens["other"] += 1
            if (first.lower_ == "it" and root is not None and
                    any(c.dep_ in {"relcl", "acl:relcl", "ccomp"} for c in root.children)):
                it_cleft += 1
            # v7cw repair: role classification replaces the v6pd proxy; the proxy is kept
            # as wh_cleft_legacy_v6_per_sentence.
            wh_role = classify_wh_sentence(sent)
            if wh_role is not None:
                wh_roles[wh_role] += 1
            if wh_role == "true_wh_cleft":
                wh_cleft += 1
            if legacy_is_wh_cleft(sent):
                wh_legacy += 1
            subj = next((t for t in sent if t.dep_ in {"nsubj", "nsubjpass", "nsubj:pass"}),
                        None)
            if subj is not None:
                if (subj.pos_ == "PRON" and sent_index > 0) or subj.lemma_.lower() in seen_lemmas:
                    given_first += 1
            if root is not None:
                left = sum(1 for t in sent if t.i < root.i and t.is_alpha)
                right = sum(1 for t in sent if t.i > root.i and t.is_alpha)
                if left + right:
                    end_weights.append(right / (left + right))
            for t in sent:
                if t.is_alpha and t.pos_ in {"NOUN", "PROPN", "VERB", "ADJ"}:
                    seen_lemmas.add(t.lemma_.lower())
        ns = len(sents)
        out = {f"open_{k}_share": rate(opens.get(k, 0), ns) for k in
               ["subject", "prepositional", "adverbial", "participial", "subordinate",
                "coordinator", "existential", "other"]}
        out["existential_there_per_sentence"] = rate(existential, ns)
        out["it_cleft_per_sentence"] = rate(it_cleft, ns)
        out["wh_cleft_per_sentence"] = rate(wh_cleft, ns)
        out["wh_cleft_legacy_v6_per_sentence"] = rate(wh_legacy, ns)
        out.update({f"wh_initial_{r}_per_sentence": rate(wh_roles[r], ns) for r in WH_ROLES})
        out["given_subject_share"] = rate(given_first, ns)
        out["end_weight_mean"] = safe_mean(end_weights)
        out["opening_type_entropy"] = shannon(list(opens.elements()))
        return out

    def _thematic(self, doc):
        sents = list(doc.sents)
        if len(sents) < 2:
            return {"theme_constant_share": None, "theme_linear_share": None,
                    "theme_new_share": None}
        subjects, contents = [], []
        for sent in sents:
            subj = next((t for t in sent if t.dep_ in {"nsubj", "nsubjpass", "nsubj:pass"}),
                        None)
            theme = subj.lemma_.lower() if subj is not None else None
            if subj is not None and subj.pos_ == "PRON" and subjects:
                theme = subjects[-1]
            subjects.append(theme)
            contents.append({t.lemma_.lower() for t in sent
                             if t.is_alpha and t.pos_ in {"NOUN", "PROPN", "VERB", "ADJ"}})
        constant, linear, new = 0, 0, 0
        for i in range(1, len(sents)):
            s = subjects[i]
            if s is None:
                continue
            if s == subjects[i - 1]:
                constant += 1
            elif s in contents[i - 1]:
                linear += 1
            else:
                new += 1
        total = constant + linear + new
        return {
            "theme_constant_share": rate(constant, total),
            "theme_linear_share": rate(linear, total),
            "theme_new_share": rate(new, total),
        }

    def _cohesion(self, doc):
        sents = list(doc.sents)
        overlaps = []
        sets = [{t.lemma_.lower() for t in s
                 if t.is_alpha and t.pos_ in {"NOUN", "PROPN", "VERB", "ADJ"}}
                for s in sents]
        for a, b in zip(sets, sets[1:]):
            if a or b:
                overlaps.append(len(a & b) / len(a | b))
        out = {"adjacent_lemma_overlap": safe_mean(overlaps)}
        if self.wordnet is None:
            out["lexical_chain_count_per100"] = None
            out["lexical_chain_length_mean"] = None
            out["synonym_switch_per100"] = None
            return out
        nouns = [t.lemma_.lower() for t in doc if t.pos_ in {"NOUN", "PROPN"} and t.is_alpha]
        chains, switches = defaultdict(list), 0
        for lemma in nouns:
            syns = self.wordnet.synsets(lemma, pos="n")[:2]
            if not syns:
                chains[("literal", lemma)].append(lemma)
                continue
            key = ("synset", syns[0].name())
            chains[key].append(lemma)
        for key, members in chains.items():
            if key[0] == "synset" and len(set(members)) > 1:
                switches += len(set(members)) - 1
        lengths = [len(v) for v in chains.values() if len(v) > 1]
        words = self._words(doc)
        out["lexical_chain_count_per100"] = rate(len(lengths), len(words), 100)
        out["lexical_chain_length_mean"] = safe_mean(lengths)
        out["synonym_switch_per100"] = rate(switches, len(words), 100)
        return out

    def _discourse(self, doc):
        sents = list(doc.sents)
        ns = len(sents)
        low = doc.text.lower()
        out, total = {}, 0
        for sense, phrases in PDTB_CONNECTIVES.items():
            n = sum(len(re.findall(r"(?<!\w)" + re.escape(p) + r"(?!\w)", low))
                    for p in phrases)
            total += n
            out[f"pdtb_{sense}_per_sentence"] = rate(n, ns)
        out["connective_total_per_sentence"] = rate(total, ns)
        initial = 0
        all_conn = [p for group in PDTB_CONNECTIVES.values() for p in group]
        for sent in sents:
            head = sent.text.strip().lower()
            if any(re.match(r"^" + re.escape(p) + r"(?:\b|$)", head) for p in all_conn):
                initial += 1
        out["connective_sentence_initial_share"] = rate(initial, ns)
        out["marker_dep_per_sentence"] = rate(sum(1 for t in doc if t.dep_ == "mark"), ns)
        out["subordinator_per_sentence"] = rate(
            sum(1 for t in doc if t.pos_ == "SCONJ"), ns)
        out["coordinator_clause_per_sentence"] = rate(
            sum(1 for t in doc if t.pos_ == "CCONJ" and t.head.pos_ in {"VERB", "AUX"}), ns)
        return out

    def _modality(self, doc):
        words = self._words(doc)
        n = len(words)
        epi = sum(1 for t in doc if t.tag_ == "MD" and t.lower_ in EPISTEMIC_MODALS)
        deo = sum(1 for t in doc if t.tag_ == "MD" and t.lower_ in DEONTIC_MODALS)
        hedges = [t for t in doc if t.lemma_.lower() in HEDGE_LEMMAS]
        boosters = [t for t in doc if t.lemma_.lower() in BOOSTER_LEMMAS]
        clause_scope = sum(1 for t in hedges
                           if any(c.dep_ in {"ccomp", "xcomp", "acl"} for c in t.children))
        negs = [t for t in doc if t.dep_ == "neg" or t.lower_ in {"not", "never", "no"}]
        neg_scope = []
        for t in negs:
            head = t.head
            neg_scope.append(len(list(head.subtree)))
        return {
            "modal_epistemic_per100": rate(epi, n, 100),
            "modal_deontic_per100": rate(deo, n, 100),
            "hedge_per100": rate(len(hedges), n, 100),
            "hedge_clause_scope_share": rate(clause_scope, len(hedges)) if hedges else None,
            "booster_per100": rate(len(boosters), n, 100),
            "hedge_to_booster_ratio": rate(len(hedges), len(boosters)) if boosters else None,
            "negation_per100": rate(len(negs), n, 100),
            "negation_scope_width_mean": safe_mean(neg_scope),
        }

    def _argument(self, doc):
        sents = list(doc.sents)
        ns = len(sents)
        claim, attributed, unattributed, reporting = 0, 0, 0, 0
        for sent in sents:
            has_claim = False
            for t in sent:
                if t.lemma_.lower() in CLAIM_VERBS and t.pos_ == "VERB":
                    if any(c.dep_ in {"ccomp", "xcomp", "dobj", "obj"} for c in t.children):
                        has_claim = True
                if t.lemma_.lower() in REPORTING_VERBS and t.pos_ == "VERB":
                    reporting += 1
            if has_claim:
                claim += 1
                text = sent.text
                if "Citeref" in text or re.search(r"\d", text) or \
                        any(t.lower_ in {"we", "our"} for t in sent):
                    attributed += 1
                else:
                    unattributed += 1
        return {
            "claim_sentence_share": rate(claim, ns),
            "claim_attributed_share": rate(attributed, claim) if claim else None,
            "claim_unattributed_per_sentence": rate(unattributed, ns),
            "reporting_verb_per_sentence": rate(reporting, ns),
        }

    def _density(self, doc):
        words = self._words(doc)
        n = len(words)
        # Predicate-style tokens, the standard approximation to idea density
        props = sum(1 for t in words if t.pos_ in {"VERB", "ADJ", "ADV", "ADP",
                                                   "CCONJ", "SCONJ"})
        clauses = sum(1 for t in doc if t.pos_ in {"VERB", "AUX"} and
                      (t.dep_ in CLAUSE_DEPS or t.dep_ in {"ROOT", "root"}))
        content = sum(1 for t in words if t.pos_ in {"NOUN", "PROPN", "VERB", "ADJ",
                                                     "ADV", "NUM"})
        return {
            "proposition_density_per100": rate(props, n, 100),
            "content_words_per_clause": rate(content, clauses),
            "words_per_clause": rate(n, clauses),
        }

    def _richness(self, doc):
        lemmas = [t.lemma_.lower() for t in doc if t.is_alpha]
        out = {
            "mtld": mtld(lemmas),
            "hdd": hdd(lemmas),
            "yule_k": yule_k(lemmas),
            "hapax_share": (rate(sum(1 for _, c in Counter(lemmas).items() if c == 1),
                                 len(set(lemmas))) if lemmas else None),
            "mean_word_length": safe_mean([len(t.text) for t in doc if t.is_alpha]),
        }
        if self.wordfreq is not None and lemmas:
            zipfs = [self.wordfreq(w, "en") for w in lemmas]
            zipfs = [z for z in zipfs if z and z > 0]
            out["zipf_mean"] = safe_mean(zipfs)
            out["zipf_sd"] = safe_sd(zipfs)
            out["rare_word_share"] = rate(sum(1 for z in zipfs if z < 3.0), len(zipfs))
            out["common_word_share"] = rate(sum(1 for z in zipfs if z >= 5.0), len(zipfs))
        else:
            for k in ["zipf_mean", "zipf_sd", "rare_word_share", "common_word_share"]:
                out[k] = None
        return out

    def _constituency(self, doc, max_words=120):
        """Constituency measurements, parsed one sentence at a time.

        benepar cannot parse a sentence longer than its encoder limit, so sentences
        above `max_words` are skipped and `const_sentence_coverage` reports the share
        actually parsed. A low coverage value means the depth and branching numbers
        describe only the shorter sentences of that document, which matters because
        long sentences are exactly where machine prose differs.
        """
        keys = ["const_depth_mean", "const_depth_max", "const_right_branch_share",
                "const_sbar_per_sentence", "const_np_per_sentence",
                "const_vp_per_sentence", "const_pp_per_sentence",
                "const_children_mean", "const_sentence_coverage",
                "const_skipped_long_share"]
        if getattr(self, "const_nlp", None) is None:
            return {k: None for k in keys}
        sents = [s.text.strip() for s in doc.sents if s.text.strip()]
        if not sents:
            return {k: None for k in keys}
        eligible = [s for s in sents if len(s.split()) <= max_words]
        skipped_long = len(sents) - len(eligible)
        depths, rights, children = [], [], []
        counts = Counter()
        parsed = 0
        trees = []
        # Batch the eligible sentences. One forward pass per sentence would dominate
        # the runtime of the whole engine. A batch that raises falls back to one
        # sentence at a time, so a single unparsable sentence costs only itself.
        try:
            for cdoc in self.const_nlp.pipe(eligible, batch_size=16):
                csent = next(iter(cdoc.sents), None)
                trees.append(csent)
        except Exception:
            trees = []
            for text in eligible:
                try:
                    cdoc = self.const_nlp(text)
                    trees.append(next(iter(cdoc.sents), None))
                except Exception:
                    trees.append(None)
        for csent in trees:
            if csent is None:
                continue
            try:
                tree = csent._.parse_string
            except Exception:
                continue
            parsed += 1
            counts["SBAR"] += tree.count("(SBAR")
            counts["NP"] += tree.count("(NP")
            counts["VP"] += tree.count("(VP")
            counts["PP"] += tree.count("(PP")
            depth, best = 0, 0
            for ch in tree:
                if ch == "(":
                    depth += 1
                    best = max(best, depth)
                elif ch == ")":
                    depth -= 1
            depths.append(best)
            try:
                kids = list(csent._.children)
                children.append(len(kids))
                if kids:
                    last = kids[-1]
                    rights.append(1 if len(list(last)) >= len(csent) / 2 else 0)
            except Exception:
                pass
        if not parsed:
            out = {k: None for k in keys}
            out["const_sentence_coverage"] = 0.0
            out["const_skipped_long_share"] = rate(skipped_long, len(sents))
            return out
        return {
            "const_depth_mean": safe_mean(depths),
            "const_depth_max": max(depths) if depths else None,
            "const_right_branch_share": safe_mean(rights),
            "const_sbar_per_sentence": rate(counts["SBAR"], parsed),
            "const_np_per_sentence": rate(counts["NP"], parsed),
            "const_vp_per_sentence": rate(counts["VP"], parsed),
            "const_pp_per_sentence": rate(counts["PP"], parsed),
            "const_children_mean": safe_mean(children),
            "const_sentence_coverage": rate(parsed, len(sents)),
            "const_skipped_long_share": rate(skipped_long, len(sents)),
        }

    def _syllables(self, word):
        w = word.lower()
        if self.cmudict is not None and w in self.cmudict:
            pron = self.cmudict[w][0]
            return sum(1 for p in pron if p[-1].isdigit()), pron
        if self.pyphen is not None:
            return len(self.pyphen.inserted(w).split("-")), None
        return None, None

    def _cadence(self, doc):
        words = [t for t in doc if t.is_alpha]
        if not words or (self.cmudict is None and self.pyphen is None):
            return {k: None for k in ["syllables_per_word", "polysyllable_share",
                                      "stress_pattern_entropy", "alliteration_per100",
                                      "sentence_final_syllables_mean"]}
        counts, stresses = [], []
        for t in words:
            n, pron = self._syllables(t.text)
            if n:
                counts.append(n)
            if pron:
                stresses.append("".join(p[-1] for p in pron if p[-1].isdigit()))
        allit = 0
        for a, b in zip(words, words[1:]):
            if a.pos_ in {"NOUN", "PROPN", "VERB", "ADJ"} and \
                    b.pos_ in {"NOUN", "PROPN", "VERB", "ADJ"} and \
                    a.text[:1].lower() == b.text[:1].lower():
                allit += 1
        finals = []
        for sent in doc.sents:
            alpha = [t for t in sent if t.is_alpha]
            if alpha:
                n, _ = self._syllables(alpha[-1].text)
                if n:
                    finals.append(n)
        return {
            "syllables_per_word": safe_mean(counts),
            "polysyllable_share": (rate(sum(1 for c in counts if c >= 3), len(counts))
                                   if counts else None),
            "stress_pattern_entropy": shannon(stresses),
            "alliteration_per100": rate(allit, len(words), 100),
            "sentence_final_syllables_mean": safe_mean(finals),
        }

    def _rhythm(self, doc):
        """Four sequences instead of one, which is what v1 was missing."""
        sent_len, clause_ct, depth_seq, comma_seq = [], [], [], []
        for sent in doc.sents:
            alpha = [t for t in sent if t.is_alpha]
            if not alpha:
                continue
            sent_len.append(len(alpha))
            clause_ct.append(len(self._clause_heads(sent)))
            depths = []
            for t in sent:
                d, node, guard = 0, t, 0
                while node.head.i != node.i and guard < 60:
                    node = node.head
                    d += 1
                    guard += 1
                depths.append(d)
            depth_seq.append(max(depths) if depths else 0)
            comma_seq.append(sum(1 for t in sent if t.text == ","))
        out = {}
        out.update(sequence_stats(sent_len, "seq_sentlen"))
        out.update(sequence_stats(clause_ct, "seq_clausect"))
        out.update(sequence_stats(depth_seq, "seq_treedepth"))
        out.update(sequence_stats(comma_seq, "seq_commas"))
        return out

    def _networks(self, doc):
        keys = ["net_word_mean_degree", "net_word_clustering", "net_word_assortativity",
                "net_word_components", "net_pos_transition_entropy",
                "net_dep_graph_density"]
        if self.nx is None:
            return {k: None for k in keys}
        words = [t.lemma_.lower() for t in doc if t.is_alpha and not t.is_stop]
        if len(words) < 10:
            return {k: None for k in keys}
        G = self.nx.Graph()
        for a, b in zip(words, words[1:]):
            if a != b:
                G.add_edge(a, b, weight=G.get_edge_data(a, b, {"weight": 0})["weight"] + 1)
        try:
            degrees = [d for _, d in G.degree()]
            assort = self.nx.degree_assortativity_coefficient(G) if G.number_of_edges() > 2 else None
        except Exception:
            degrees, assort = [], None
        pos_seq = [t.pos_ for t in doc if t.is_alpha]
        transitions = list(zip(pos_seq, pos_seq[1:]))
        D = self.nx.DiGraph()
        for t in doc:
            if t.head.i != t.i and t.is_alpha:
                D.add_edge(t.head.pos_, t.pos_, key=t.dep_)
        return {
            "net_word_mean_degree": safe_mean(degrees),
            "net_word_clustering": (self.nx.average_clustering(G)
                                    if G.number_of_nodes() > 2 else None),
            "net_word_assortativity": (assort if assort is None or
                                       not math.isnan(assort) else None),
            "net_word_components": self.nx.number_connected_components(G),
            "net_pos_transition_entropy": shannon(transitions),
            "net_dep_graph_density": (self.nx.density(D)
                                      if D.number_of_nodes() > 1 else None),
        }

    def _authorship(self, doc):
        """Content-independent profiles for a Burrows Delta comparison."""
        words = [t.lower_ for t in doc if t.is_alpha]
        n = len(words)
        if not n:
            return {"fw_profile": None, "char3_profile": None, "pos3_profile": None}
        counts = Counter(words)
        fw = {w: (counts.get(w, 0) / n) * 100 for w in FUNCTION_WORDS}
        text = doc.text.lower()
        char3 = Counter(text[i:i + 3] for i in range(len(text) - 2))
        top_char = dict(Counter({k: v / max(1, len(text) - 2)
                                 for k, v in char3.items()}).most_common(60))
        pos_seq = [t.pos_ for t in doc if t.is_alpha]
        pos3 = Counter(tuple(pos_seq[i:i + 3]) for i in range(len(pos_seq) - 2))
        top_pos = {"_".join(k): v / max(1, len(pos_seq) - 2)
                   for k, v in pos3.most_common(60)}
        return {"fw_profile": fw, "char3_profile": top_char, "pos3_profile": top_pos}

    def _coreference(self, text, doc):
        keys = ["coref_chains_per100", "coref_chain_length_mean", "coref_chain_length_max",
                "coref_pronoun_distance_mean", "coref_unresolved_pronoun_share",
                "entity_grid_ss_share", "entity_grid_so_share", "entity_grid_os_share",
                "entity_grid_coherence"]
        if self.coref is None:
            return {k: None for k in keys}
        try:
            pred = self.coref.predict(texts=[text])[0]
            clusters = pred.get_clusters(as_strings=False)
        except Exception:
            return {k: None for k in keys}
        words = self._words(doc)
        lengths = [len(c) for c in clusters]
        sents = list(doc.sents)
        # map character offsets to sentence index
        def sent_of(char_start):
            for i, s in enumerate(sents):
                if s.start_char <= char_start < s.end_char:
                    return i
            return None
        distances = []
        for c in clusters:
            ordered = sorted(c, key=lambda span: span[0])
            for prev, cur in zip(ordered, ordered[1:]):
                distances.append(max(0, cur[0] - prev[1]))
        pronouns = [t for t in doc if t.pos_ == "PRON"]
        in_chain = set()
        for c in clusters:
            for span in c:
                for t in doc:
                    if t.idx >= span[0] and t.idx < span[1] and t.pos_ == "PRON":
                        in_chain.add(t.i)
        # entity grid over coreference chains
        roles = defaultdict(dict)
        for ci, c in enumerate(clusters):
            for span in c:
                si = sent_of(span[0])
                if si is None:
                    continue
                role = "X"
                for t in doc:
                    if span[0] <= t.idx < span[1]:
                        if t.dep_ in {"nsubj", "nsubjpass", "nsubj:pass"}:
                            role = "S"
                        elif t.dep_ in {"dobj", "obj", "pobj", "iobj"} and role != "S":
                            role = "O"
                # subject outranks object, object outranks other mention
                rank = {"S": 3, "O": 2, "X": 1}
                current = roles[ci].get(si)
                if current is None or rank[role] > rank[current]:
                    roles[ci][si] = role
        ss = so = os_ = shared = 0
        pairs = 0
        for si in range(len(sents) - 1):
            pairs += 1
            for ci in roles:
                a, b = roles[ci].get(si), roles[ci].get(si + 1)
                if a and b:
                    shared += 1
                    if a == "S" and b == "S":
                        ss += 1
                    elif a == "S" and b in {"O", "X"}:
                        so += 1
                    elif a in {"O", "X"} and b == "S":
                        os_ += 1
        return {
            "coref_chains_per100": rate(len(clusters), len(words), 100),
            "coref_chain_length_mean": safe_mean(lengths),
            "coref_chain_length_max": max(lengths) if lengths else None,
            "coref_pronoun_distance_mean": safe_mean(distances),
            "coref_unresolved_pronoun_share": (rate(len(pronouns) - len(in_chain),
                                                    len(pronouns)) if pronouns else None),
            "entity_grid_ss_share": rate(ss, shared) if shared else None,
            "entity_grid_so_share": rate(so, shared) if shared else None,
            "entity_grid_os_share": rate(os_, shared) if shared else None,
            "entity_grid_coherence": rate(shared, pairs) if pairs else None,
        }

    def _stanza_agreement(self, text, spacy_feats):
        """Second parser on the same text, reported as agreement rather than merged.

        Two parsers disagreeing on passive rate or clause count is information about
        measurement reliability. Merging them would hide it.
        """
        keys = ["stanza_passive_per_sentence", "stanza_clauses_per_sentence",
                "stanza_dep_distance_mean", "parser_passive_abs_diff",
                "parser_clause_abs_diff"]
        if self.stanza_pipe is None:
            return {k: None for k in keys}
        try:
            sdoc = self.stanza_pipe(text[:20000])
        except Exception:
            return {k: None for k in keys}
        n_sent = len(sdoc.sentences) or 1
        passive, clauses, dists = 0, 0, []
        for sent in sdoc.sentences:
            for w in sent.words:
                if w.deprel in {"nsubj:pass", "aux:pass", "csubj:pass"}:
                    if w.deprel == "nsubj:pass":
                        passive += 1
                if w.deprel in {"root", "advcl", "acl", "acl:relcl", "ccomp", "xcomp",
                                "csubj", "conj"} and w.upos in {"VERB", "AUX"}:
                    clauses += 1
                if w.head:
                    dists.append(abs(w.head - w.id))
        s_pass = passive / n_sent
        s_clause = clauses / n_sent
        out = {
            "stanza_passive_per_sentence": s_pass,
            "stanza_clauses_per_sentence": s_clause,
            "stanza_dep_distance_mean": safe_mean(dists),
        }
        sp = spacy_feats.get("passive_per_sentence")
        sc = spacy_feats.get("clauses_per_sentence")
        out["parser_passive_abs_diff"] = abs(sp - s_pass) if sp is not None else None
        out["parser_clause_abs_diff"] = abs(sc - s_clause) if sc is not None else None
        return out


# ---------------------------------------------------------------------------
# Reliability labels. Read these before quoting any number.
# ---------------------------------------------------------------------------
FEATURE_RELIABILITY = {
    # parsed: read directly off a dependency or constituency parse
    "parsed": [
        "dep_", "clause_", "clauses_", "finite_clause_share", "nonfinite_clause_share",
        "sentence_type_", "np_", "pp_chain", "pos_", "passive_",
        "agentless_passive_share", "first_person_subject_share", "ing_", "const_",
        "proposition_density_per100", "content_words_per_clause", "words_per_clause",
        "open_", "existential_there_per_sentence", "n_tokens", "n_sentences",
        "n_paragraphs", "words_per_sentence_mean", "content_word_share",
        "noun_to_verb_ratio", "adjacent_lemma_overlap", "mean_word_length",
        "modal_epistemic_per100", "modal_deontic_per100", "negation_per100",
        "marker_dep_per_sentence", "subordinator_per_sentence",
        "coordinator_clause_per_sentence",
    ],
    # model: output of a trained component that has its own error rate
    "model": ["coref_", "entity_grid_", "stanza_"],
    # agreement: the same quantity from two different parsers, so the difference is a
    # statement about measurement reliability rather than about the text
    "agreement": ["parser_"],
    # lexicon: a word list or dictionary lookup, complete but sense blind
    "lexicon": ["hedge_", "booster_", "pdtb_", "connective_", "zipf_", "rare_word_share",
                "common_word_share", "syllables_per_word", "polysyllable_share",
                "stress_pattern_entropy", "sentence_final_syllables_mean",
                "lexical_chain_", "synonym_switch_per100"],
    # proxy: a rule over parser output, not a validated annotation
    "proxy": ["it_cleft", "wh_cleft", "given_subject_share", "end_weight_mean",
              "theme_", "claim_", "reporting_verb_per_sentence", "alliteration_per100",
              "inanimate_subject_share", "negation_scope_width_mean",
              "hedge_clause_scope_share"],
    # exploratory: sensitive to length and needs a shuffled control before interpretation
    "exploratory": ["seq_", "net_", "mtld", "hdd", "yule_k", "hapax_share",
                    "pos_trigram_", "dep_motif_entropy", "opening_type_entropy"],
}


def reliability_of(feature):
    # Exact-name overrides come first. These are computed from a parse, but they are
    # entropies and repetition rates over token sequences, so they move with document
    # length and need a shuffled control before interpretation. Labeling them "parsed"
    # would invite quoting them as structural findings.
    if feature in RELIABILITY_OVERRIDES:
        return RELIABILITY_OVERRIDES[feature]
    for label, prefixes in FEATURE_RELIABILITY.items():
        for p in prefixes:
            if feature.startswith(p) or feature == p.rstrip("_"):
                return label
    return "unlabeled"


RELIABILITY_OVERRIDES = {
    "pos_trigram_entropy": "exploratory",
    "pos_trigram_top_share": "exploratory",
    "pos_trigram_repeat_rate": "exploratory",
    "dep_motif_entropy": "exploratory",
    "dep_relation_entropy": "exploratory",
    "opening_type_entropy": "exploratory",
    "net_pos_transition_entropy": "exploratory",
    "stress_pattern_entropy": "exploratory",
    "dep_distance_max": "exploratory",
    "dep_tree_depth_max": "exploratory",
    "clause_embedding_depth_max": "exploratory",
    "const_depth_max": "exploratory",
    "coref_chain_length_max": "exploratory",
    "capitalized_repeat_types": "exploratory",
    # extraction dependent rather than authored: a LaTeX or PDF pipeline decides these
    "n_paragraphs": "extraction",
    "bold_markers_per100": "extraction",
    "heading_lines": "extraction",
    "bullet_lines": "extraction",
    "dash_per100": "extraction",
    "sentence_type_fragment_share": "extraction",
    "fragment_proxy_rate": "extraction",
}
