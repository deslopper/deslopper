"""TEMPLATE for a new classical artifact. Copy this file, rename the class and `name`, implement build/score and
(optionally) target_for/met, then either add the module to plugins/__init__.py or list it in DESLOP_PLUGINS.
tests/test_artifact_plugins.py checks every registered plugin with the same contract.

Not imported by default (the file name starts with an underscore)."""
from collections import Counter

from .. import Artifact, register, words
from ..common import chunk_stats


# @register   # uncomment in your copy
class MyArtifact(Artifact):
    name = "my_artifact"                 # unique; the built file is <outdir>/my_artifact.json
    library = "counting"                 # what it is built with, and the published method it follows
    description = "one plain sentence on what it measures"
    NEEDS = {"human"}                    # corpus sides it needs: "human", "contrast"
    fire_z = 1.0                         # a finding fires at |z| >= fire_z

    def build(self, docs, outdir, **kw):
        hum = [d["text"] for d in docs if d["side"] == "human"]
        stats, n = chunk_stats(hum, lambda c: {"example_rate": 100 * Counter(words(c))["example"] / max(1, len(words(c)))})
        return self.write(outdir, {"stats": stats}, {"human_docs": len(hum), "human_chunks": n})

    def score(self, text, ctx):
        st = self.data["stats"]["example_rate"]
        v = 100 * Counter(words(text))["example"] / max(1, len(words(text)))
        z = (v - st["mean"]) / max(st["sd"], 1e-6)
        return {"distance": max(0.0, abs(z) - 1), "findings": [{"key": "example_rate", "z": z, "value": v, "human": st["mean"],
                                                               "direction": "too_high" if z > 0 else "too_low"}]}
