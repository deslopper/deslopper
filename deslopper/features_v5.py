#!/usr/bin/env python3
"""Successor feature layer over the deployed v3-rich parser engine.

`parser_features.py` and `source_compare.py` in this tree are byte-identical copies of
the deployed v3-rich files. Nothing here edits them. `EngineV5` subclasses the deployed
`Engine`, runs it unchanged, then

1. replaces the nine verified measurement defects with correctly named keys and sets the
   defective keys to null with a `deprecated` status, so an old name never silently
   changes meaning;
2. adds zero-install features that use only packages and data already installed;
3. records a status for every emitted key in `_feature_status`.

Null handling contract
----------------------
Every key is either a number or null. A null always has one status in `_feature_status`:

* `deprecated:<reason>`  the old key is known to be invalid or misnamed; use the named
  replacement;
* `unavailable:<backend>`  the backend did not load or raised on this text;
* `undefined:<reason>`  the quantity has no value on this text, for example a share
  whose denominator is zero, or TextTiling on a text too short to segment.

Non-null keys have status `ok`. A missing backend never becomes 0.
"""

import math
import re
from collections import Counter

from .parser_features import Engine, rate, safe_mean, reliability_of

V5_VERSION = "v5feat-1.0.0"

# ---------------------------------------------------------------------------
# Defect register. Each old key maps to its reason and replacement keys.
# ---------------------------------------------------------------------------
DEPRECATED = {
    "dep_obj_per100": ("spaCy en_core_web_trf uses ClearNLP labels; 'obj' never occurs, "
                       "value is always 0", ["dep_dobj_per100", "ud_obj_per100"]),
    "dep_case_per100": ("ClearNLP 'case' marks only possessive 's; not the UD relation",
                        ["dep_case_spacy_possessive_per100", "ud_case_per100"]),
    "dep_nmod_per100": ("ClearNLP 'nmod' is not the UD relation",
                        ["dep_nmod_spacy_per100", "ud_nmod_per100"]),
    "modal_epistemic_per100": ("'should' was in both modal sets and counted twice",
                               ["modal_epistemic_excl_should_per100", "modal_should_per100"]),
    "modal_deontic_per100": ("'should' was in both modal sets and counted twice",
                             ["modal_deontic_excl_should_per100", "modal_should_per100"]),
    "rare_word_share": ("words absent from wordfreq were dropped, biasing the share "
                        "downward on technical prose",
                        ["rare_word_share_incl_oov", "wordfreq_oov_share"]),
    "coref_pronoun_distance_mean": ("measures character gaps between consecutive mentions "
                                    "of any type, not pronoun distance",
                                    ["coref_mention_gap_chars_mean",
                                     "coref_pronoun_antecedent_gap_tokens_mean"]),
    "coref_unresolved_pronoun_share": ("counts first and second person pronouns, which the "
                                       "coreference model rarely clusters",
                                       ["coref_unresolved_third_person_pronoun_share"]),
    "alliteration_per100": ("compares first letters, not first sounds",
                            ["alliteration_phonetic_per100"]),
    "it_cleft_per_sentence": ("also matches extraposition such as 'It is clear that'",
                              ["it_cleft_strict_per_sentence",
                               "it_extraposition_per_sentence"]),
}
# The connective rates keep their values but are relabeled; they are sense blind.
SENSE_BLIND_PREFIX = "pdtb_"

EPISTEMIC_EXCL_SHOULD = {"may", "might", "could", "would", "can", "will"}
DEONTIC_EXCL_SHOULD = {"must", "shall", "ought"}

# Single-word connectives with frequent non-discourse readings (temporal, quantity,
# additive adverb, comparison). The `_unambiguous` rates exclude them.
AMBIGUOUS_CONNECTIVES = {"when", "since", "while", "also", "still", "as", "then", "so",
                         "and", "but", "or", "after", "before", "once", "until", "yet",
                         "rather", "instead", "indeed", "overall", "because"}

FIRST_SECOND_PERSON = {"i", "me", "my", "mine", "myself", "we", "us", "our", "ours",
                       "ourselves", "you", "your", "yours", "yourself", "yourselves"}

DEMONSTRATIVE_OPENERS = {"this", "these", "those", "such", "that"}

CITATION_PATTERNS = [
    re.compile(r"\[\s*\d+(?:\s*[,\u2013\-]\s*\d+)*\s*\]"),                # [3], [1, 4-6]
    re.compile(r"\([A-Z][A-Za-z\-]+(?: et al\.)?(?:,| and [A-Z][A-Za-z\-]+,)? \d{4}[a-z]?"
               r"(?:; ?[A-Z][A-Za-z\-]+(?: et al\.)?,? \d{4}[a-z]?)*\)"),  # (Li et al., 2026)
    re.compile(r"[A-Z][A-Za-z\-]+ et al\. \(\d{4}[a-z]?\)"),               # Li et al. (2026)
    re.compile(r"\\cite[pt]?\*?\{[^}]*\}"),                               # \cite{...}
    re.compile(r"Citeref"),                                               # project sentinel
]
NUMBER_RE = re.compile(r"(?<![A-Za-z])[-+]?\d+(?:[.,]\d+)*(?:\s?%)?")


# ---------------------------------------------------------------------------
# Pure helpers. These take plain Python values so they can be unit tested without models.
# ---------------------------------------------------------------------------
def first_phoneme(word, cmu):
    """First phoneme of the first CMUdict pronunciation, stress digit removed; None if absent."""
    if cmu is None:
        return None
    prons = cmu.get(word.lower())
    if not prons or not prons[0]:
        return None
    return re.sub(r"\d", "", prons[0][0])


def alliteration_phonetic(pairs, cmu):
    """pairs: adjacent content-word pairs (a, b). Returns (hits, evaluable_pairs).

    A pair is evaluable only when both words are in CMUdict. Pairs with an unknown word are
    excluded from the denominator rather than guessed from spelling.
    """
    if cmu is None:
        return None, 0
    hits = evaluable = 0
    for a, b in pairs:
        pa, pb = first_phoneme(a, cmu), first_phoneme(b, cmu)
        if pa is None or pb is None:
            continue
        evaluable += 1
        if pa == pb:
            hits += 1
    return hits, evaluable


def zipf_with_oov(lemmas, zipf_fn, rare=3.0):
    """Return in-vocabulary zipf values, OOV count, and rare share with OOV counted rare."""
    if zipf_fn is None or not lemmas:
        return None
    vals = [zipf_fn(w, "en") for w in lemmas]
    inv = [z for z in vals if z and z > 0]
    oov = len(vals) - len(inv)
    return {
        "wordfreq_oov_share": oov / len(vals),
        "rare_word_share_incl_oov": (sum(1 for z in inv if z < rare) + oov) / len(vals),
    }


def informative_dirichlet_log_odds(counts_a, counts_b, prior_counts=None, alpha0=None):
    """Monroe, Colaresi and Quinn (2008) log-odds with an informative Dirichlet prior.

    Returns {word: (delta, z)} where positive delta means the word is more typical of A.
    `prior_counts` defaults to counts_a + counts_b; `alpha0` scales the prior to the size
    of the background (default: total background count).
    """
    prior = Counter(prior_counts) if prior_counts is not None else counts_a + counts_b
    a0 = float(alpha0 if alpha0 is not None else sum(prior.values()))
    tot_prior = float(sum(prior.values())) or 1.0
    na, nb = float(sum(counts_a.values())), float(sum(counts_b.values()))
    out = {}
    for w in set(counts_a) | set(counts_b):
        aw = a0 * prior.get(w, 0) / tot_prior
        if aw <= 0:
            aw = 0.01
        ya, yb = counts_a.get(w, 0), counts_b.get(w, 0)
        la = math.log((ya + aw) / (na + a0 - ya - aw))
        lb = math.log((yb + aw) / (nb + a0 - yb - aw))
        delta = la - lb
        var = 1.0 / (ya + aw) + 1.0 / (yb + aw)
        out[w] = (delta, delta / math.sqrt(var))
    return out


def opening_repetition(openers):
    """openers: lowercased first word per sentence (in order). Returns shares or None."""
    if len(openers) < 2:
        return None
    pairs = list(zip(openers, openers[1:]))
    consec = sum(1 for a, b in pairs if a and a == b)
    counts = Counter(o for o in openers if o)
    repeated = sum(c for c in counts.values() if c > 1)
    return {"open_consecutive_same_word_share": consec / len(pairs),
            "open_repeated_word_sentence_share": repeated / len(openers)}


# ---------------------------------------------------------------------------
# Engine successor
# ---------------------------------------------------------------------------
class EngineV5(Engine):
    def __init__(self, *args, want_textstat=True, want_texttiling=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.textstat = None
        self.texttiler = None
        if want_textstat:
            try:
                import textstat
                self.textstat = textstat
                self.backends["textstat"] = getattr(textstat, "__version__", "present")
            except Exception as exc:
                self.errors["textstat"] = repr(exc)
        if want_texttiling:
            try:
                from nltk.tokenize import TextTilingTokenizer
                from nltk.corpus import stopwords
                stopwords.words("english")
                self.texttiler = TextTilingTokenizer
                self.backends["texttiling"] = "nltk"
            except Exception as exc:
                self.errors["texttiling"] = repr(exc)

    # The deployed Engine calls _features_for per document; we extend it.
    def _features_for(self, text, doc):
        feats = super()._features_for(text, doc)
        status = {}
        sdoc = self._stanza_doc(text)
        clusters = self._coref_clusters(text)
        new, undefined = {}, {}
        for part in (self._fix_dependency(doc, sdoc), self._fix_modality(doc),
                     self._fix_discourse(doc), self._fix_wordfreq(doc),
                     self._fix_coreference(doc, clusters), self._fix_alliteration(doc),
                     self._fix_it_cleft(doc), self._information_density(doc),
                     self._openings(doc), self._numbers_citations(doc, text),
                     self._tense_aspect_mood(doc), self._punctuation_roles(doc),
                     self._ud_counts(sdoc), self._topic_segments(text),
                     self._readability(text),
                     self._cross_paragraph_reuse(doc, text, clusters)):
            undefined.update(part.pop("_undefined", {}))
            new.update(part)
        for k in DEPRECATED:
            if k in feats:
                feats[k] = None
                status[k] = "deprecated:" + DEPRECATED[k][0]
        feats.update(new)
        for k, v in feats.items():
            if k.startswith("_") or k in status:
                continue
            if v is None:
                status[k] = undefined.get(k) or self._null_reason(k)
            else:
                status[k] = "ok"
        feats["_feature_status"] = status
        feats["_feature_version"] = V5_VERSION
        return feats

    def _null_reason(self, key):
        backend_of = [("ud_", "stanza"), ("stanza_", "stanza"), ("coref_", "coref"),
                      ("entity_grid_", "coref"), ("readability_", "textstat"),
                      ("texttiling_", "texttiling"), ("alliteration_phonetic", "cmudict"),
                      ("zipf_", "wordfreq"), ("rare_word_share_incl_oov", "wordfreq"),
                      ("wordfreq_", "wordfreq"), ("common_word_share", "wordfreq"),
                      ("const_", "benepar")]
        for prefix, backend in backend_of:
            if key.startswith(prefix):
                if backend in self.errors or (backend not in self.backends):
                    return f"unavailable:{backend}"
        return "undefined:empty denominator or too little text"

    # -- shared second passes -------------------------------------------------
    def _stanza_doc(self, text):
        if self.stanza_pipe is None:
            return None
        try:
            return self.stanza_pipe(text[:20000])
        except Exception:
            return None

    def _coref_clusters(self, text):
        if self.coref is None:
            return None
        try:
            return self.coref.predict(texts=[text])[0].get_clusters(as_strings=False)
        except Exception:
            return None

    # -- defect fixes -----------------------------------------------------------
    def _fix_dependency(self, doc, sdoc):
        words = self._words(doc)
        n = len(words)
        rels = Counter(t.dep_ for t in words)
        return {"dep_case_spacy_possessive_per100": rate(rels.get("case", 0), n, 100),
                "dep_nmod_spacy_per100": rate(rels.get("nmod", 0), n, 100)}

    def _fix_modality(self, doc):
        n = len(self._words(doc))
        md = [t.lower_ for t in doc if t.tag_ == "MD"]
        return {
            "modal_epistemic_excl_should_per100":
                rate(sum(1 for m in md if m in EPISTEMIC_EXCL_SHOULD), n, 100),
            "modal_deontic_excl_should_per100":
                rate(sum(1 for m in md if m in DEONTIC_EXCL_SHOULD), n, 100),
            "modal_should_per100": rate(sum(1 for m in md if m == "should"), n, 100),
        }

    def _fix_discourse(self, doc):
        from .parser_features import PDTB_CONNECTIVES
        ns = len(list(doc.sents))
        low = doc.text.lower()
        out, total = {}, 0
        for sense, phrases in PDTB_CONNECTIVES.items():
            keep = [p for p in phrases if p not in AMBIGUOUS_CONNECTIVES]
            c = sum(len(re.findall(r"(?<!\w)" + re.escape(p) + r"(?!\w)", low)) for p in keep)
            total += c
            out[f"pdtb_{sense}_unambiguous_per_sentence"] = rate(c, ns)
        out["connective_unambiguous_total_per_sentence"] = rate(total, ns)
        return out

    def _fix_wordfreq(self, doc):
        lemmas = [t.lemma_.lower() for t in doc if t.is_alpha]
        res = zipf_with_oov(lemmas, self.wordfreq)
        if res is None:
            return {"wordfreq_oov_share": None, "rare_word_share_incl_oov": None}
        return res

    def _fix_coreference(self, doc, clusters):
        keys = ["coref_mention_gap_chars_mean", "coref_pronoun_antecedent_gap_tokens_mean",
                "coref_unresolved_third_person_pronoun_share"]
        if clusters is None:
            return {k: None for k in keys}
        char_to_tok = {}
        for t in doc:
            for c in range(t.idx, t.idx + len(t.text)):
                char_to_tok[c] = t
        gaps_chars, pron_gaps = [], []
        in_chain = set()
        for c in clusters:
            ordered = sorted(c, key=lambda s: s[0])
            for prev, cur in zip(ordered, ordered[1:]):
                gaps_chars.append(max(0, cur[0] - prev[1]))
                cur_tok = char_to_tok.get(cur[0])
                prev_tok = char_to_tok.get(max(prev[0], prev[1] - 1))
                if cur_tok is not None and prev_tok is not None and cur_tok.pos_ == "PRON" \
                        and cur[1] - cur[0] <= len(cur_tok.text) + 1:
                    pron_gaps.append(max(0, cur_tok.i - prev_tok.i))
            for s in c:
                for ch in range(s[0], s[1]):
                    t = char_to_tok.get(ch)
                    if t is not None and t.pos_ == "PRON":
                        in_chain.add(t.i)
        third = [t for t in doc if t.pos_ == "PRON" and t.lower_ not in FIRST_SECOND_PERSON]
        unresolved = sum(1 for t in third if t.i not in in_chain)
        return {
            "coref_mention_gap_chars_mean": safe_mean(gaps_chars),
            "coref_pronoun_antecedent_gap_tokens_mean": safe_mean(pron_gaps),
            "coref_unresolved_third_person_pronoun_share":
                (unresolved / len(third)) if third else None,
        }

    def _fix_alliteration(self, doc):
        content = {"NOUN", "PROPN", "VERB", "ADJ"}
        words = [t for t in doc if t.is_alpha]
        pairs = [(a.text, b.text) for a, b in zip(words, words[1:])
                 if a.pos_ in content and b.pos_ in content]
        hits, evaluable = alliteration_phonetic(pairs, self.cmudict)
        out = {"alliteration_phonetic_per100": None,
               "alliteration_phonetic_evaluable_pair_share": None}
        if hits is not None and words:
            out["alliteration_phonetic_per100"] = rate(hits, len(words), 100)
            out["alliteration_phonetic_evaluable_pair_share"] = \
                (evaluable / len(pairs)) if pairs else None
        return out

    def _fix_it_cleft(self, doc):
        """Separate true it-clefts from extraposition.

        Extraposition: 'It is clear that ...', 'It is important to note ...' (adjectival
        predicate plus a that-clause or infinitive). Cleft: 'It was the encoder that
        failed', 'It was in 2019 that ...' (nominal or prepositional focus plus a relative
        or that-clause). Heuristic over the spaCy parse; needs the validation set before use.
        """
        sents = list(doc.sents)
        cleft = extra = 0
        for sent in sents:
            toks = [t for t in sent if not t.is_space and not t.is_punct]
            if not toks or toks[0].lower_ != "it":
                continue
            root = next((t for t in sent if t.dep_ in {"ROOT", "root"}), None)
            if root is None or root.lemma_ != "be":
                continue
            kids = list(root.children)
            that_clause = any(c.dep_ in {"ccomp", "advcl"} for c in kids)
            relcl_on_focus = any(g.dep_ in {"relcl", "acl:relcl", "ccomp", "acl"}
                                 for c in kids if c.dep_ in {"attr", "prep"}
                                 for g in c.children)
            infinitive = any(c.dep_ == "xcomp" for c in kids)
            adjectival = any(c.dep_ == "acomp" or (c.dep_ == "attr" and c.pos_ == "ADJ")
                             for c in kids)
            nominal_focus = any(c.dep_ == "attr" and c.pos_ in {"NOUN", "PROPN", "PRON", "NUM"}
                                for c in kids) or any(c.dep_ == "prep" for c in kids)
            if adjectival and (that_clause or infinitive):
                extra += 1
            elif nominal_focus and (relcl_on_focus or that_clause):
                cleft += 1
        ns = len(sents)
        return {"it_cleft_strict_per_sentence": rate(cleft, ns),
                "it_extraposition_per_sentence": rate(extra, ns)}

    # -- new zero-install features ------------------------------------------------
    def _information_density(self, doc):
        content = {"NOUN", "PROPN", "VERB", "ADJ", "ADV"}
        seen_lem, seen_ent = set(), set()
        new_lem, new_ent, new_num, shares = [], [], [], []
        seen_num = set()
        for sent in doc.sents:
            lem = [t.lemma_.lower() for t in sent if t.is_alpha and t.pos_ in content]
            fresh = [l for l in lem if l not in seen_lem]
            new_lem.append(len(set(fresh)))
            if lem:
                shares.append(len([l for l in lem if l not in seen_lem]) / len(lem))
            seen_lem.update(lem)
            ents = {e.text.lower() for e in sent.ents}
            new_ent.append(len(ents - seen_ent))
            seen_ent |= ents
            nums = {t.text for t in sent if t.like_num or t.pos_ == "NUM"}
            new_num.append(len(nums - seen_num))
            seen_num |= nums
        return {
            "info_new_content_lemmas_per_sentence": safe_mean(new_lem),
            "info_new_content_lemma_share_mean": safe_mean(shares),
            "info_new_entities_per_sentence": safe_mean(new_ent),
            "info_new_numbers_per_sentence": safe_mean(new_num),
        }

    def _openings(self, doc):
        openers, bigrams, demo = [], [], 0
        sents = list(doc.sents)
        for sent in sents:
            toks = [t for t in sent if not t.is_space and not t.is_punct]
            if not toks:
                continue
            openers.append(toks[0].lower_)
            bigrams.append(" ".join(t.lower_ for t in toks[:2]))
            if toks[0].lower_ in DEMONSTRATIVE_OPENERS and toks[0].dep_ != "mark":
                demo += 1
        out = {"open_consecutive_same_word_share": None,
               "open_repeated_word_sentence_share": None,
               "open_repeated_bigram_sentence_share": None,
               "open_demonstrative_share": rate(demo, len(openers)) if openers else None,
               "_undefined": {}}
        rep = opening_repetition(openers)
        if rep is None:
            for k in ["open_consecutive_same_word_share", "open_repeated_word_sentence_share",
                      "open_repeated_bigram_sentence_share"]:
                out["_undefined"][k] = "undefined:fewer than two sentences"
        else:
            out.update(rep)
            bc = Counter(bigrams)
            out["open_repeated_bigram_sentence_share"] = \
                sum(c for c in bc.values() if c > 1) / len(bigrams)
        paras = [p for p in doc.text.split("\n\n") if p.strip()]
        firsts = [p.strip().split()[0].lower().strip(".,;:()") for p in paras if p.split()]
        out["para_open_repeated_word_share"] = (
            sum(c for c in Counter(firsts).values() if c > 1) / len(firsts)
            if len(firsts) >= 2 else None)
        if len(firsts) < 2:
            out["_undefined"]["para_open_repeated_word_share"] = \
                "undefined:fewer than two paragraphs"
        return out

    def _numbers_citations(self, doc, text):
        sents = list(doc.sents)
        ns = len(sents)
        cite_spans = []
        for pat in CITATION_PATTERNS:
            cite_spans += [m.span() for m in pat.finditer(text)]
        cite_spans = sorted(set(cite_spans))
        sent_with_cite = sum(1 for s in sents
                             if any(s.start_char <= a < s.end_char for a, _ in cite_spans))
        # numbers outside citation spans
        def in_cite(i):
            return any(a <= i < b for a, b in cite_spans)
        nums = [m for m in NUMBER_RE.finditer(text) if not in_cite(m.start())]
        sent_with_num = sum(1 for s in sents
                            if any(s.start_char <= m.start() < s.end_char for m in nums))
        n = len(self._words(doc))
        return {
            "numbers_per100": rate(len(nums), n, 100),
            "number_sentence_share": rate(sent_with_num, ns),
            "citations_per_sentence": rate(len(cite_spans), ns),
            "citation_sentence_share": rate(sent_with_cite, ns),
        }

    def _tense_aspect_mood(self, doc):
        fin = [t for t in doc if t.pos_ in {"VERB", "AUX"} and "Fin" in t.morph.get("VerbForm")]
        heads = [t for t in doc if t.pos_ == "VERB"]
        prog = perf = 0
        for v in heads:
            auxes = [c for c in v.children if c.dep_ in {"aux", "auxpass"}]
            if v.tag_ == "VBG" and any(a.lemma_ == "be" for a in auxes):
                prog += 1
            if v.tag_ == "VBN" and any(a.lemma_ == "have" for a in auxes):
                perf += 1
        nf = len(fin)
        tense = Counter(t.morph.get("Tense")[0] if t.morph.get("Tense") else "none" for t in fin)
        mood_imp = sum(1 for t in fin if "Imp" in t.morph.get("Mood"))
        modal = sum(1 for t in fin if t.tag_ == "MD")
        nv = len(heads)
        return {
            "finite_past_share": rate(tense.get("Past", 0), nf) if nf else None,
            "finite_present_share": rate(tense.get("Pres", 0), nf) if nf else None,
            "finite_modal_share": rate(modal, nf) if nf else None,
            "imperative_share": rate(mood_imp, nf) if nf else None,
            "progressive_aspect_share": rate(prog, nv) if nv else None,
            "perfect_aspect_share": rate(perf, nv) if nv else None,
            "tense_switch_per_sentence": self._tense_switches(doc),
        }

    def _tense_switches(self, doc):
        seq = []
        for sent in doc.sents:
            root = next((t for t in sent if t.dep_ == "ROOT"), None)
            if root is None:
                continue
            fin = [t for t in [root] + [c for c in root.children if c.dep_ in {"aux", "auxpass"}]
                   if t.morph.get("Tense")]
            if fin:
                seq.append(fin[0].morph.get("Tense")[0])
        if len(seq) < 2:
            return None
        return sum(1 for a, b in zip(seq, seq[1:]) if a != b) / (len(seq) - 1)

    def _punctuation_roles(self, doc):
        roles = Counter()
        n_comma = 0
        root_i = {}
        for sent in doc.sents:
            r = next((t for t in sent if t.dep_ in {"ROOT", "root"}), None)
            root_i[sent.start] = r.i if r is not None else None
        for t in doc:
            if t.text == ",":
                n_comma += 1
                nxt = doc[t.i + 1] if t.i + 1 < len(doc) else None
                prv = doc[t.i - 1] if t.i > 0 else None
                if nxt is not None and nxt.dep_ == "cc":
                    roles["comma_before_coordinator"] += 1
                elif nxt is not None and nxt.tag_ == "VBG" and nxt.dep_ in {"advcl", "acl", "xcomp"}:
                    roles["comma_before_participial_tail"] += 1
                elif nxt is not None and (nxt.dep_ == "appos" or nxt.head.dep_ == "appos"):
                    roles["comma_appositive"] += 1
                elif nxt is not None and nxt.head.dep_ == "relcl" and nxt.lower_ in {"which", "who"}:
                    roles["comma_nonrestrictive_relative"] += 1
                elif root_i.get(t.sent.start) is not None and t.i < root_i[t.sent.start]:
                    roles["comma_before_main_verb"] += 1
                else:
                    roles["comma_other"] += 1
        n = len(self._words(doc))
        # v7cw repair: colon roles are classified by colon_whcleft.classify_colon. The v6pd
        # counts are reproduced exactly and kept under *_legacy_v6_per100 keys.
        from .colon_whcleft import colon_counts, COLON_ROLES
        colon_roles, colon_legacy = colon_counts(doc)
        colon_list = colon_legacy["list"]
        colon_clause = colon_roles["clause_relation"]
        out = {f"{k}_per100": rate(roles.get(k, 0), n, 100) for k in
               ["comma_before_coordinator", "comma_before_participial_tail", "comma_appositive",
                "comma_nonrestrictive_relative", "comma_before_main_verb", "comma_other"]}
        out.update({
            "comma_per100": rate(n_comma, n, 100),
            "colon_before_list_per100": rate(colon_list, n, 100),
            "colon_before_clause_per100": rate(colon_clause, n, 100),
            "colon_before_clause_legacy_v6_per100": rate(colon_legacy["clause"], n, 100),
            "semicolon_per100": rate(sum(1 for t in doc if t.text == ";"), n, 100),
            "parenthesis_open_per100": rate(sum(1 for t in doc if t.text == "("), n, 100),
            "em_dash_per100": rate(doc.text.count("\u2014"), n, 100),
        })
        out.update({f"colon_role_{r}_per100": rate(colon_roles[r], n, 100) for r in COLON_ROLES})
        return out

    UD_RELS = ["obj", "iobj", "nmod", "case", "obl", "amod", "compound", "nsubj",
               "nsubj:pass", "csubj", "advcl", "acl", "acl:relcl", "ccomp", "xcomp", "conj",
               "cc", "mark", "appos", "advmod", "det", "nummod", "parataxis", "expl"]

    def _ud_counts(self, sdoc):
        keys = [f"ud_{r.replace(':', '_')}_per100" for r in self.UD_RELS]
        if sdoc is None:
            return {k: None for k in keys}
        words = [w for s in sdoc.sentences for w in s.words if w.upos != "PUNCT"]
        c = Counter(w.deprel for w in words)
        return {f"ud_{r.replace(':', '_')}_per100": rate(c.get(r, 0), len(words), 100)
                for r in self.UD_RELS}

    def _topic_segments(self, text):
        keys = ["texttiling_segments", "texttiling_segments_per1000_words",
                "texttiling_segment_to_paragraph_ratio"]
        out = {k: None for k in keys}
        if self.texttiler is None:
            return out
        paras = [p for p in text.split("\n\n") if p.strip()]
        nwords = len(text.split())
        try:
            segs = self.texttiler().tokenize(text)
        except Exception as exc:
            out["_undefined"] = {k: "undefined:texttiling cannot segment this text "
                                 f"({type(exc).__name__})" for k in keys}
            return out
        segs = [s for s in segs if s.strip()]
        out["texttiling_segments"] = len(segs)
        out["texttiling_segments_per1000_words"] = 1000.0 * len(segs) / max(1, nwords)
        out["texttiling_segment_to_paragraph_ratio"] = len(segs) / len(paras) if paras else None
        return out

    def _readability(self, text):
        names = ["flesch_reading_ease", "flesch_kincaid_grade", "gunning_fog",
                 "coleman_liau_index", "automated_readability_index",
                 "dale_chall_readability_score", "smog_index"]
        out = {f"readability_{n}": None for n in names}
        if self.textstat is None or not text.strip():
            return out
        for n in names:
            try:
                out[f"readability_{n}"] = float(getattr(self.textstat, n)(text))
            except Exception:
                out[f"readability_{n}"] = None
        return out

    def _cross_paragraph_reuse(self, doc, text, clusters):
        paras, pos = [], 0
        for block in text.split("\n\n"):
            if block.strip():
                paras.append((pos, pos + len(block)))
            pos += len(block) + 2
        out = {"para_adjacent_noun_lemma_jaccard_mean": None,
               "para_entity_reuse_share": None,
               "coref_chain_multi_paragraph_share": None,
               "coref_chain_paragraph_span_mean": None,
               "_undefined": {}}
        if len(paras) < 2:
            for k in list(out):
                if not k.startswith("_"):
                    out["_undefined"][k] = "undefined:fewer than two paragraphs"
            return out

        def para_of(ch):
            for i, (a, b) in enumerate(paras):
                if a <= ch < b:
                    return i
            return None
        nouns = [set() for _ in paras]
        ents = [set() for _ in paras]
        for t in doc:
            p = para_of(t.idx)
            if p is not None and t.pos_ in {"NOUN", "PROPN"} and t.is_alpha:
                nouns[p].add(t.lemma_.lower())
        for e in doc.ents:
            p = para_of(e.start_char)
            if p is not None:
                ents[p].add(e.text.lower())
        jac = [len(a & b) / len(a | b) for a, b in zip(nouns, nouns[1:]) if a | b]
        out["para_adjacent_noun_lemma_jaccard_mean"] = safe_mean(jac)
        all_ents = Counter(e for s in ents for e in s)
        out["para_entity_reuse_share"] = (sum(1 for e, c in all_ents.items() if c > 1) /
                                          len(all_ents)) if all_ents else None
        if clusters is not None and clusters:
            spans = [len({para_of(s[0]) for s in c} - {None}) for c in clusters]
            out["coref_chain_multi_paragraph_share"] = sum(1 for s in spans if s > 1) / len(spans)
            out["coref_chain_paragraph_span_mean"] = safe_mean(spans)
        return out


# Reliability classes for the new keys, read alongside parser_features.reliability_of.
V5_RELIABILITY = {
    "ud_": "direct parser output (Stanza UD)",
    "dep_case_spacy_possessive": "direct parser output", "dep_nmod_spacy": "direct parser output",
    "modal_": "direct parser output", "pdtb_": "lexicon measurement (sense blind)",
    "connective_unambiguous": "lexicon measurement",
    "wordfreq_oov_share": "lexicon measurement", "rare_word_share_incl_oov": "lexicon measurement",
    "coref_": "trained-model prediction", "alliteration_phonetic": "lexicon measurement",
    "it_cleft_strict": "heuristic", "it_extraposition": "heuristic",
    "info_": "heuristic", "open_": "direct parser output", "para_": "heuristic",
    "numbers_per100": "heuristic", "number_sentence_share": "heuristic",
    "citation": "heuristic", "finite_": "direct parser output", "imperative_share":
    "direct parser output", "progressive_aspect": "direct parser output",
    "perfect_aspect": "direct parser output", "tense_switch": "heuristic",
    "comma_": "heuristic", "colon_": "heuristic", "semicolon_": "direct count",
    "parenthesis_": "direct count", "em_dash_": "direct count",
    "texttiling_": "exploratory", "readability_": "external instrument (formula)",
}


def reliability_v5(key):
    for p, label in V5_RELIABILITY.items():
        if key.startswith(p):
            return label
    return reliability_of(key)
