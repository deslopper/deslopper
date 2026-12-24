"""v7 feature layer: v6 (unchanged, imported) plus the paragraph diagnostics.

EngineV7 runs EngineV6 unchanged and appends document-level keys from paragraph_analysis, computed
with the same spaCy pipeline. Every added key starts with `struct_` (the v5 layer already uses `para_` for three cross-paragraph keys). Values are numbers, or null with
a reason in `_feature_status`. The added keys are uncalibrated diagnostics (see
paragraph_analysis.py); none feeds a rule, threshold or edit.
"""
from . import paragraph_analysis as pa
from .features_v6 import EngineV6, V6_VERSION, reliability_v6

V7_VERSION = f"{V6_VERSION}+{pa.VERSION}"
PARA_RELIABILITY = "development diagnostic, uncalibrated thresholds, not validated against human judgments"


def para_keys(summary):
    out, status = {}, {}
    for k, v in summary.items():
        if k == "graph_explicit_by_sense":
            for sense in ("temporal", "contingency", "comparison", "expansion", "restatement"):
                out["struct_explicit_%s_edges" % sense] = v.get(sense, 0)
                status["struct_explicit_%s_edges" % sense] = "ok"
            continue
        if isinstance(v, str):
            continue
        key = "struct_" + k
        out[key] = v
        if v is not None:
            status[key] = "ok"
        elif k.startswith("nx_"):
            status[key] = summary.get("nx_status", "unavailable:networkx")
        elif k.startswith("redundancy_embedding"):
            status[key] = summary.get("redundancy_embedding_status", "unavailable:embedding model")
        else:
            status[key] = "undefined:not computable for this text"
    return out, status


class EngineV7(EngineV6):
    def _features_for(self, text, doc):
        feats = super()._features_for(text, doc)
        status = feats.get("_feature_status", {})
        try:
            res = pa.analyze(text, nlp=self.nlp)
            vals, st = para_keys(res["summary"])
        except Exception as exc:  # noqa: BLE001 - never fail the whole profile on a diagnostic
            vals, st = {}, {"struct_analysis": "unavailable:%s" % type(exc).__name__}
        feats.update(vals)
        status.update(st)
        feats["_feature_status"] = status
        feats["_feature_version"] = V7_VERSION
        return feats


def reliability_v7(key):
    if key.startswith("struct_"):
        return PARA_RELIABILITY
    return reliability_v6(key)


__all__ = ["EngineV7", "V7_VERSION", "para_keys", "reliability_v7"]
