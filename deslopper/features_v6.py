#!/usr/bin/env python3
"""v6 feature layer: v5 (unchanged, imported) plus processing-difficulty keys.

`features_v5.py`, `parser_features.py` and every other copied file in this tree are
byte-identical to the v5 successor tree `v5feat-1.0.0`. EngineV6 runs EngineV5
unchanged and appends the `pd_*` keys from `processing_difficulty.py`, with the same null
contract (`_feature_status`).
"""
from .features_v5 import EngineV5, V5_VERSION, reliability_v5
from .processing_difficulty import (PD_KEYS, PD_REGISTER, PD_VERSION, WordNetLexicon,
                                   processing_difficulty)

V6_VERSION = f"{V5_VERSION}+{PD_VERSION}"


class EngineV6(EngineV5):
    def __init__(self, *args, reference=None, bin_weights=None, lexicon=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.pd_reference = reference
        self.pd_bin_weights = bin_weights
        self.pd_lex = lexicon if lexicon is not None else WordNetLexicon()
        if self.pd_lex.available:
            self.backends["pd_wordnet"] = "nltk"
        else:
            self.errors["pd_wordnet"] = "wordnet not loadable"
        if reference is not None:
            self.backends["pd_reference"] = {
                "label": reference.label, "sentences": reference.n_sentences,
                "tokens": reference.n_tokens, "lm": reference.lm is not None,
                "lm_error": reference.lm_error}

    def _features_for(self, text, doc):
        feats = super()._features_for(text, doc)
        status = feats.get("_feature_status", {})
        sents = [list(s) for s in doc.sents]
        vals, st = processing_difficulty(sents, lex=self.pd_lex, reference=self.pd_reference,
                                         bin_weights=self.pd_bin_weights)
        feats.update(vals)
        status.update(st)
        feats["_feature_status"] = status
        feats["_feature_version"] = V6_VERSION
        return feats


def reliability_v6(key):
    if key in PD_REGISTER:
        r = PD_REGISTER[key]
        return f"{r['reliability']} [{r['validation']}]"
    return reliability_v5(key)


__all__ = ["EngineV6", "V6_VERSION", "PD_KEYS", "reliability_v6"]
