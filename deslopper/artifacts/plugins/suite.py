"""The suite's existing analyses as artifacts, so every capability goes through the same detect, target, rewrite and
coverage path: engine measurements against a length-adjusted human reference (Biber-type grammatical and rhetorical
dimensions, rhythm, discourse), the sentence rules, and the bundled word lists with their TF-IDF evidence."""
import math
import re

import numpy as np

from .. import Artifact, register, sentences, words, chunks, capped


def _analysis(text, ctx):
    """Engine profile and sentence diagnoses, computed once per text (ctx cache)."""
    cache = ctx.setdefault("_analysis", {})
    if text not in cache:
        an = ctx["analyzer"]; lock = ctx.get("analyzer_lock")
        if lock: lock.acquire()
        try:
            feats = {k: v for k, v in an.profile(text).items() if not k.startswith("_")}
            diag = an.diagnose(text, section=ctx.get("section", "introduction"))
        finally:
            if lock: lock.release()
        cache[text] = (feats, diag)
    return cache[text]


@register
class EngineDims(Artifact):
    name = "engine_dims"
    library = "feature engine v7 (spaCy en_core_web_trf and the suite's measurements); Biber-type dimensions as in Reinhart et al. (2025)"
    description = "every engine measurement compared with a length-adjusted human reference; direction from the human-versus-contrast effect"
    NEEDS = {"human", "contrast"}
    fire_z = 0.5

    def build(self, docs, outdir, analyzer=None, max_chunks=600, **kw):
        """Fit, for every measurement, value ~ b0 + b1 log(1+words) + b2 log(1+words)^2 on human chunks; SD of the
        residual; effect = mean contrast residual / SD. Parser-heavy: max_chunks bounds the cost."""
        from ...native_rewrite import SuiteAnalyzer
        an = analyzer or SuiteAnalyzer()
        def prof(side):
            rows = []
            for d in docs:
                if d["side"] != side: continue
                for c in chunks(d["text"], 250)[:3]:
                    rows.append((len(c.split()), {k: v for k, v in an.profile(c).items() if not k.startswith("_")}))
                    if len(rows) >= max_chunks: return rows
            return rows
        H, C = prof("human"), prof("contrast")
        ref = {}
        for k in {k for _, f in H for k, v in f.items() if isinstance(v, (int, float))}:
            pts = [(math.log1p(w), f[k]) for w, f in H if isinstance(f.get(k), (int, float)) and math.isfinite(f[k])]
            if len(pts) < 30: continue
            L = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
            X = np.vstack([np.ones_like(L), L, L * L]).T; b, *_ = np.linalg.lstsq(X, y, rcond=None)
            sd = float(np.std(y - X @ b, ddof=3))
            if not sd: continue
            cr = [(f[k] - (b[0] + b[1] * math.log1p(w) + b[2] * math.log1p(w) ** 2)) / sd for w, f in C
                  if isinstance(f.get(k), (int, float)) and math.isfinite(f[k])]
            ref[k] = {"coef": [float(x) for x in b], "sd": sd, "effect": float(np.mean(cr)) if cr else 0.0}
        return self.write(outdir, {"reference": ref}, {"human_chunks": len(H), "contrast_chunks": len(C), "measurements": len(ref)})

    def score(self, text, ctx):
        from ... import native_rewrite as nr
        feats, _ = _analysis(text, ctx)
        reg = ctx.setdefault("_eng", nr.implemented_engine_capabilities()[0])
        tg, checked = nr.measurement_targets(feats, len(text.split()), self.data["reference"], reg)
        tm = [c["toward_model"] for c in checked.values() if "toward_model" in c]
        F = [{"key": t["key"], "z": t["toward_model_sd"], "direction": t["direction"].replace(" ", "_"), "definition": t["definition"],
              "family": t["family"], "zraw": t["z"]} for t in tg]
        return {"distance": float(np.mean([max(0.0, capped(x)) for x in tm])) if tm else 0.0, "findings": F,
                "mean_toward_model": float(np.mean([capped(x) for x in tm])) if tm else 0.0}

    def target_for(self, f, text, ctx):
        return {"artifact": self.name, "key": f["key"], "direction": f["direction"], "priority": min(abs(f["z"]), 5),
                "text": "%s (%s): %s, %+.1f SD from human academic writing" % (f["key"], f["definition"], f["direction"].replace("_", " "), f["zraw"]),
                "before": None, "after": []}

    def met(self, target, old_text, new_text, ctx):
        from ... import native_rewrite as nr
        feats, _ = _analysis(new_text, ctx)
        v = nr.toward_model(feats, len(new_text.split()), self.data["reference"], target["key"])
        return v is not None and v < target["priority"]


@register
class SentenceRules(Artifact):
    name = "sentence_rules"
    BUILD_FREE = True
    library = "the suite's sentence diagnoses (engine v7 rules, including section G of the standalone prompt)"
    description = "sentence-level rule findings with their cause, span and fix"
    NEEDS = set()
    fire_z = 1.0

    def score(self, text, ctx):
        _, diag = _analysis(text, ctx)
        F = []
        for r in diag:
            if r.get("severity_total", 0) < 1: continue
            for d in r["diagnoses"]:
                F.append({"key": "%s:%s" % (d.get("rule_id") or "?", d["root_cause"]), "z": float(r.get("severity_total", 1)),
                          "direction": "too_high", "span": str(d.get("span", ""))[:200], "why": d.get("why", ""), "fix": d.get("rewrite_strategy", "")})
        return {"distance": len(F) / max(1, len(sentences(text))), "findings": F}

    def targets(self, text, ctx, k=2):
        F = sorted(self.score(text, ctx)["findings"], key=lambda f: -f["z"])
        seen, out = set(), []
        for f in F:   # one target per rule; the E2 missing-determiner rule is capped
            if f["key"] in seen or f["key"].startswith("H1"): continue   # H1 (house dash style) is the punctuation artifact's job
            seen.add(f["key"]); out.append(self.target_for(f, text, ctx))
            if len(out) >= k: break
        return out

    def target_for(self, f, text, ctx):
        return {"artifact": self.name, "key": f["key"], "direction": "too_high", "priority": min(f["z"], 5) * (0.5 if f["key"].startswith("E2") else 1),
                "text": "%s: \"%s\". %s Fix: %s" % (f["key"], f["span"], f["why"], f["fix"]), "before": None, "after": []}

    def met(self, target, old_text, new_text, ctx):
        return not any(f["key"] == target["key"] for f in self.score(new_text, ctx)["findings"])


@register
class WordLists(Artifact):
    name = "word_lists"
    BUILD_FREE = True
    library = "the bundled public word lists (slop-term tiers and model-explanation lexicons)"
    description = ("terms from every bundled public word list; the assistant-chat word lists and assistant-contrast "
                   "TF-IDF evidence are not shipped in the public build")
    NEEDS = set()
    fire_z = 1.0

    def score(self, text, ctx):
        from ... import native_rewrite as nr
        vocab = ctx.get("paper_vocabulary", lambda w: False)
        hits, _ = nr.wordlist_hits(text)
        F = [{"key": w, "z": 1.0 + 0.2 * len(ls), "direction": "too_high", "lists": ls[:3]} for w, ls in hits.items() if not vocab(w)]
        for v in nr.vocabulary_evidence(text):
            if not vocab(v["word"]) and v["word"] not in hits:
                F.append({"key": v["word"], "z": 1.0 + v["tfidf"] / 10, "direction": "too_high", "lists": ["TF-IDF %.1f, z %+.1f" % (v["tfidf"], v["logodds_z"])]})
        return {"distance": 100 * len(F) / max(1, len(words(text))) / 5, "findings": F}

    def target_for(self, f, text, ctx):
        return {"artifact": self.name, "key": f["key"], "direction": "too_high", "priority": min(f["z"], 3),
                "text": "word-list term \"%s\" (%s): replace it with a plain word of the same meaning that an author in the field would use; delete it only when it adds nothing (never delete a qualifier such as explicitly, directly or fully)" % (
                    f["key"], "; ".join(f["lists"])), "before": None, "after": []}

    def met(self, target, old_text, new_text, ctx):
        return re.search(r"(?<![\w-])%s(?![\w-])" % re.escape(target["key"]), new_text.lower()) is None
