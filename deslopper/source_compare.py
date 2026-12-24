#!/usr/bin/env python3
"""Compare a candidate rewrite with its original source.

Two rules require this comparison to support their evidentiary claim:
  D7, newly introduced non-progressive `-ing` forms
  D9, newly introduced decorative colons or U+2014 characters

D1 and D6 also become stronger with a source, but both have bounded standalone cues.
"""

import re
import statistics
from collections import Counter

from .parser_features import mtld
from .paired_discoveries import EVALUATIVE_ADJECTIVES, TECHNICAL_ADJECTIVES


def _words(doc):
    return [t for t in doc if t.is_alpha]


def _rate(n, d, scale=100.0):
    return scale * n / max(1, d)


def _snippet(text, char, width=50):
    a = max(0, char - width)
    b = min(len(text), char + width)
    return re.sub(r"\s+", " ", text[a:b]).strip()


def lexical_stats(doc, zipf_frequency):
    words = _words(doc)
    lemmas = [t.lemma_.lower() for t in words]
    nontechnical = [t for t in words if t.pos_ in {"VERB", "ADJ", "ADV"}
                    and not t.ent_type_ and not t.text.isupper()
                    and t.lemma_.lower() not in TECHNICAL_ADJECTIVES]
    freqs = [zipf_frequency(t.lemma_.lower(), "en") for t in nontechnical]
    return {
        "mtld": mtld(lemmas),
        "mean_nontechnical_word_length": (
            statistics.mean(len(t.text) for t in nontechnical) if nontechnical else None),
        "mean_nontechnical_zipf": statistics.mean(freqs) if freqs else None,
        "common_nontechnical_share": (
            sum(x >= 5.0 for x in freqs) / len(freqs) if freqs else None),
        "words": len(words),
    }


def ing_stats(doc):
    words = _words(doc)
    counts = Counter()
    forms = []
    for t in doc:
        if t.tag_ != "VBG":
            continue
        progressive = any(c.lemma_ == "be" and c.dep_.startswith("aux") for c in t.children)
        if progressive:
            counts["progressive"] += 1
            continue
        counts[t.dep_ or "other"] += 1
        counts["nonprogressive"] += 1
        forms.append(t.text)
    return {
        "words": len(words),
        "counts": dict(counts),
        "nonprogressive_per100": _rate(counts["nonprogressive"], len(words)),
        "forms": forms,
    }


def adjective_stats(doc):
    words = _words(doc)
    terms = [t.lemma_.lower() for t in doc if t.dep_ == "amod"
             and t.lemma_.lower() in EVALUATIVE_ADJECTIVES
             and t.lemma_.lower() not in TECHNICAL_ADJECTIVES]
    return {"words": len(words), "terms": terms,
            "per100": _rate(len(terms), len(words))}


def punctuation_stats(text):
    out = {}
    for name, char in [("colon", ":"), ("long_dash", "\u2014")]:
        positions = [m.start() for m in re.finditer(re.escape(char), text)]
        out[name] = {"count": len(positions),
                     "examples": [_snippet(text, p) for p in positions[:8]]}
    return out


def _diag(rule_id, label, source_value, candidate_value, difference, evidence,
          correction, severity, status="source comparison"):
    return {
        "rule_id": rule_id,
        "label": label,
        "source": source_value,
        "candidate": candidate_value,
        "difference": difference,
        "evidence": evidence,
        "correction": correction,
        "severity": severity,
        "status": status,
    }


def compare(engine, source_text, candidate_text):
    """Return source-dependent diagnoses and all underlying measurements."""
    try:
        from wordfreq import zipf_frequency
    except Exception:
        zipf_frequency = lambda _word, _lang: 0.0

    source_doc = engine.nlp(source_text[:400000])
    candidate_doc = engine.nlp(candidate_text[:400000])
    results = []

    # D1. Require two of three movements, not one noisy statistic.
    ls = lexical_stats(source_doc, zipf_frequency)
    lc = lexical_stats(candidate_doc, zipf_frequency)
    movements = []
    if ls["mtld"] is not None and lc["mtld"] is not None:
        movements.append(("MTLD", lc["mtld"] - ls["mtld"], 20.0, "high"))
    if ls["mean_nontechnical_word_length"] is not None and lc["mean_nontechnical_word_length"] is not None:
        movements.append(("mean word length",
                          lc["mean_nontechnical_word_length"] - ls["mean_nontechnical_word_length"],
                          0.15, "high"))
    if ls["mean_nontechnical_zipf"] is not None and lc["mean_nontechnical_zipf"] is not None:
        movements.append(("mean word frequency",
                          lc["mean_nontechnical_zipf"] - ls["mean_nontechnical_zipf"],
                          -0.08, "low"))
    triggered = [x for x in movements if (x[3] == "high" and x[1] >= x[2])
                 or (x[3] == "low" and x[1] <= x[2])]
    if len(triggered) >= 2:
        results.append(_diag(
            "D1", "lexical overediting relative to the source", ls, lc,
            {name: round(delta, 4) for name, delta, _threshold, _direction in movements},
            "Paper holdout: mean word length rose in all 51 rewrites, common-word share fell "
            "in 50 of 51, and mean frequency fell in 48 of 51.",
            "Restore plain precise verbs and adjectives from the source. Preserve every "
            "defined technical term.", 3))

    # D6. Identify exact added evaluative adjectives.
    a_s = adjective_stats(source_doc)
    a_c = adjective_stats(candidate_doc)
    added = list((Counter(a_c["terms"]) - Counter(a_s["terms"])).elements())
    if added and a_c["per100"] > a_s["per100"]:
        results.append(_diag(
            "D6", "evaluative adjectives introduced by the rewrite", a_s, a_c,
            {"added": added, "per100": round(a_c["per100"] - a_s["per100"], 4)},
            "Paper holdout: adjectival modifiers rose by 2.396 per 100 words, 78 percent of "
            "51 pairs positive; bounded standalone detector 5 model hits and zero human.",
            "Remove an added adjective only when it changes no factual condition. Keep every "
            "technical restriction.", 2))

    # D7. Source required after the standalone detector failed the paper holdout.
    i_s = ing_stats(source_doc)
    i_c = ing_stats(candidate_doc)
    delta_count = i_c["counts"].get("nonprogressive", 0) - i_s["counts"].get("nonprogressive", 0)
    delta_rate = i_c["nonprogressive_per100"] - i_s["nonprogressive_per100"]
    added_forms = list((Counter(i_c["forms"]) - Counter(i_s["forms"])).elements())
    if delta_count >= 1 and delta_rate > 0:
        results.append(_diag(
            "D7", "non-progressive `-ing` forms introduced by the rewrite", i_s, i_c,
            {"added_count": delta_count, "per100": round(delta_rate, 4),
             "candidate_only_forms": added_forms[:20]},
            "Discovery set rose, but paper holdout was nearly null and the standalone "
            "detector fired 40 times on model text against 36 human. A source is required.",
            "For each added form, restore the specific relation it replaced. Keep progressive "
            "tense and existing author participles.", 2))

    # D9. Count introduction relative to source. Long dash still also fires H1 standalone.
    p_s = punctuation_stats(source_text)
    p_c = punctuation_stats(candidate_text)
    introduced = {}
    for name in ("colon", "long_dash"):
        delta = p_c[name]["count"] - p_s[name]["count"]
        if delta > 0:
            introduced[name] = {"added_count": delta,
                                "candidate_examples": p_c[name]["examples"]}
    if introduced:
        results.append(_diag(
            "D9", "decorative punctuation introduced by the rewrite", p_s, p_c,
            introduced,
            "Length-matched rewrites: U+2014 rose by 0.389 per 100 words with 44 of 137 "
            "adding one; colons rose by 0.275 with 38 of 137 adding one. Human source "
            "passages also use both, so only introduction relative to a source is forensic.",
            "Inspect each added mark. Remove response labels and decorative appositions; keep "
            "a colon before a real list, definition or explanatory continuation.", 2))

    return {
        "source_words": len(_words(source_doc)),
        "candidate_words": len(_words(candidate_doc)),
        "diagnoses": results,
        "measurements": {"D1_source": ls, "D1_candidate": lc,
                         "D6_source": a_s, "D6_candidate": a_c,
                         "D7_source": i_s, "D7_candidate": i_c,
                         "D9_source": p_s, "D9_candidate": p_c},
    }
