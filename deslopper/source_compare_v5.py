#!/usr/bin/env python3
"""Successor of source_compare.py with corrected rule D1 null handling.

The deployed `source_compare.compare` has two D1 defects:

1. When wordfreq cannot be imported it substitutes a function returning 0.0, so the
   mean-word-frequency criterion silently reads every word as maximally rare and can fire
   with no error.
2. A word absent from wordfreq receives frequency 0 and is kept, while the parser engine
   drops it. The two paths disagree, and technical vocabulary pulls the mean down.

This module keeps D6, D7 and D9 exactly as deployed (it calls the deployed `compare`) and
replaces only D1:

* no wordfreq: the frequency fields are null, the criterion is reported in
  `D1_status["unavailable"]`, and D1 is decided on the remaining criteria;
* wordfreq present: out-of-vocabulary words are excluded from the mean and the common
  share, and their share is reported as `nontechnical_oov_share`;
* D1 still needs two triggered criteria. With fewer than two evaluable criteria it is
  `not_evaluable`, never a silent pass or fire.
"""

import statistics

from . import source_compare as sc
from .parser_features import mtld
from .paired_discoveries import TECHNICAL_ADJECTIVES

D1_RULE = [("MTLD", "mtld", 20.0, "high"),
           ("mean word length", "mean_nontechnical_word_length", 0.15, "high"),
           ("mean word frequency", "mean_nontechnical_zipf", -0.08, "low")]


def load_zipf():
    try:
        from wordfreq import zipf_frequency
        return zipf_frequency
    except Exception:
        return None


def lexical_stats_v5(doc, zipf_frequency):
    words = [t for t in doc if t.is_alpha]
    lemmas = [t.lemma_.lower() for t in words]
    nontechnical = [t for t in words if t.pos_ in {"VERB", "ADJ", "ADV"}
                    and not t.ent_type_ and not t.text.isupper()
                    and t.lemma_.lower() not in TECHNICAL_ADJECTIVES]
    out = {
        "mtld": mtld(lemmas),
        "mean_nontechnical_word_length": (
            statistics.mean(len(t.text) for t in nontechnical) if nontechnical else None),
        "mean_nontechnical_zipf": None,
        "common_nontechnical_share": None,
        "nontechnical_oov_share": None,
        "wordfreq_available": zipf_frequency is not None,
        "words": len(words),
    }
    if zipf_frequency is not None and nontechnical:
        vals = [zipf_frequency(t.lemma_.lower(), "en") for t in nontechnical]
        inv = [v for v in vals if v and v > 0]
        out["nontechnical_oov_share"] = (len(vals) - len(inv)) / len(vals)
        if inv:
            out["mean_nontechnical_zipf"] = statistics.mean(inv)
            out["common_nontechnical_share"] = sum(v >= 5.0 for v in inv) / len(inv)
    return out


def d1_evaluate(ls, lc):
    """Pure D1 decision. Returns (fired, status)."""
    evaluated, unavailable, triggered, deltas = [], [], [], {}
    for name, key, threshold, direction in D1_RULE:
        a, b = ls.get(key), lc.get(key)
        if a is None or b is None:
            reason = "wordfreq unavailable" if key == "mean_nontechnical_zipf" and \
                not (ls.get("wordfreq_available") and lc.get("wordfreq_available")) \
                else "undefined: too little text or no eligible words"
            unavailable.append({"criterion": name, "reason": reason})
            continue
        d = b - a
        deltas[name] = round(d, 4)
        evaluated.append(name)
        if (direction == "high" and d >= threshold) or (direction == "low" and d <= threshold):
            triggered.append(name)
    if len(evaluated) < 2:
        state = "not_evaluable"
    else:
        state = "fired" if len(triggered) >= 2 else "not_fired"
    return state == "fired", {"state": state, "evaluated": evaluated,
                              "unavailable": unavailable, "triggered": triggered,
                              "deltas": deltas}


def compare_v5(engine, source_text, candidate_text, zipf_frequency="auto"):
    zipf = load_zipf() if zipf_frequency == "auto" else zipf_frequency
    base = sc.compare(engine, source_text, candidate_text)
    base["diagnoses"] = [d for d in base["diagnoses"] if d.get("rule_id") != "D1"]
    src = engine.nlp(source_text[:400000])
    cand = engine.nlp(candidate_text[:400000])
    ls, lc = lexical_stats_v5(src, zipf), lexical_stats_v5(cand, zipf)
    fired, status = d1_evaluate(ls, lc)
    if fired:
        base["diagnoses"].insert(0, sc._diag(
            "D1", "lexical overediting relative to the source", ls, lc, status["deltas"],
            "Paper holdout: mean word length rose in all 51 rewrites, common-word share fell "
            "in 50 of 51, and mean frequency fell in 48 of 51.",
            "Restore plain precise verbs and adjectives from the source. Preserve every "
            "defined technical term.", 3))
    base["measurements"]["D1_source"] = ls
    base["measurements"]["D1_candidate"] = lc
    base["measurements"]["D1_status"] = status
    base["d1_version"] = "v5feat-1.0.0"
    return base
