"""Sentence mood as an artifact: imperative, interrogative, declarative and fragment shares,
the share of short declaratives, and runs of short flat declaratives, against a human reference.

build    parses human chunks of about 120 words (and contrast chunks when the corpus has them) and stores, for every
         measure, the human mean and SD and the contrast effect ((contrast mean - human mean) / human SD);
score    measures the passage; a measure gives a finding when it is at least fire_z human SD from the human mean in the
         direction of the contrast effect (a measure without a contrast effect of at least 0.2 SD gives none). Every
         run of RUN_MIN or more consecutive declaratives of at most RUN_WORDS words is a finding of its own, with the
         run as its span (key short_flat_run_at:<index of its first sentence>);
targets  says which sentences to combine or vary, with the human level.
The fragment and declarative shares are reported but never targeted: fragments depend on how the text was extracted
(headings, list items, equations), and the declarative share is the complement of the others.
"""
import threading

import numpy as np

from .. import Artifact, register, chunks
from ... import sentence_mood as sm

TARGETED = ("short_declarative_share", "short_flat_runs_per100_sentences", "imperative_share", "interrogative_share")
MEASURES = TARGETED + ("declarative_share", "fragment_share")
# a floor on the human SD so that a reference with almost no variation cannot give an unbounded z (shares: 1 point)
SD_FLOOR = {k: (1.0 if k.endswith("per100_sentences") else 0.01) for k in MEASURES}
_LOCK = threading.Lock()
_NLP = {}


def _parser(ctx):
    """The suite's own parser (spaCy en_core_web_trf through the analyzer) when it is in the context: the mood rule
    was verified with it. Otherwise ctx["nlp"], otherwise en_core_web_trf loaded once."""
    an = ctx.get("analyzer") if ctx else None
    if an is not None and getattr(an, "engine", None) is not None and an.engine.nlp is not None:
        return an.engine.nlp, ctx.get("analyzer_lock")
    if ctx and ctx.get("nlp") is not None:
        return ctx["nlp"], ctx.get("nlp_lock")
    if "trf" not in _NLP:
        import spacy
        _NLP["trf"] = spacy.load("en_core_web_trf")
    return _NLP["trf"], _LOCK


def records(text, ctx):
    cache = ctx.setdefault("_mood", {}) if ctx is not None else {}
    if text not in cache:
        nlp, lock = _parser(ctx)
        if lock: lock.acquire()
        try:
            cache[text] = sm.sentence_records(nlp(text))
        finally:
            if lock: lock.release()
    return cache[text]


def summarise(profiles):
    out = {}
    for k in MEASURES:
        v = np.array([p[k] for p in profiles if k in p], float)
        if len(v): out[k] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "n": int(len(v))}
    return out


@register
class SentenceMood(Artifact):
    name = "sentence_mood"
    library = "spaCy parse with the sentence-mood rule of deslopper/sentence_mood.py (verified on en_core_web_trf)"
    description = ("share of imperative, interrogative, declarative and fragment sentences, share of short declaratives "
                   "(at most %d words), and runs of %d or more consecutive declaratives of at most %d words, against "
                   "human text" % (sm.SHORT_WORDS, sm.RUN_MIN, sm.RUN_WORDS))
    NEEDS = {"human"}
    NEEDS_PARSER = True   # build and score parse with spaCy; the plugin contract test skips the build without it
    fire_z = 1.0
    min_effect = 0.2

    # ---- building
    @staticmethod
    def chunk_profile(chunk, ctx):
        return sm.mood_profile(records(chunk, ctx))

    def finish(self, human_profiles, contrast_profiles, outdir, meta):
        H = summarise(human_profiles); C = summarise(contrast_profiles) if contrast_profiles else {}
        effect = {k: (C[k]["mean"] - H[k]["mean"]) / max(H[k]["sd"], SD_FLOOR[k]) for k in H if k in C}
        meta = dict(meta, human_chunks=len(human_profiles), contrast_chunks=len(contrast_profiles or []),
                    short_words=sm.SHORT_WORDS, run_words=sm.RUN_WORDS, run_min=sm.RUN_MIN)
        return self.write(outdir, {"human": H, "contrast": C, "effect": effect}, meta)

    def build(self, docs, outdir, nlp=None, max_chunks=3000, size=120, **kw):
        ctx = {"nlp": nlp, "_mood": {}} if nlp is not None else {"_mood": {}}
        def profs(side):
            texts = [d["text"] for d in docs if d["side"] == side]
            per_doc = max(1, max_chunks // max(1, len(texts))); out = []
            for t in texts:
                cs = chunks(t, size)
                if len(cs) > per_doc: cs = [cs[int(i * len(cs) / per_doc)] for i in range(per_doc)]
                out += [p for p in (self.chunk_profile(c, ctx) for c in cs) if p]
            return out
        return self.finish(profs("human"), profs("contrast"), outdir, {"parser": getattr(nlp, "meta", {}).get("name", "en_core_web_trf")})

    # ---- using
    def score(self, text, ctx):
        recs = records(text, ctx); prof = sm.mood_profile(recs)
        H, E = self.data["human"], self.data.get("effect", {})
        F, toward = [], []
        for k in MEASURES:
            if k not in prof or k not in H: continue
            z = (prof[k] - H[k]["mean"]) / max(H[k]["sd"], SD_FLOOR[k]); eff = E.get(k, 0.0)
            if k not in TARGETED or abs(eff) < self.min_effect: continue
            t = z if eff > 0 else -z
            toward.append(max(0.0, min(3.0, t)))
            if t >= self.fire_z:
                F.append({"key": k, "z": t, "zraw": z, "direction": "too_high" if eff > 0 else "too_low", "value": prof[k],
                          "human": H[k]["mean"], "sentences": len(recs)})
        for a, b in sm.short_flat_runs(recs):
            F.append({"key": "short_flat_run_at:%d" % a, "z": float(b - a), "direction": "too_high",
                      "span": " ".join(r[2] for r in recs[a:b])[:300], "words": [r[1] for r in recs[a:b]]})
        dist = (float(np.mean(toward)) if toward else 0.0) + len(sm.short_flat_runs(recs)) / max(1, len(recs))
        return {"distance": dist, "findings": F, "profile": prof}

    def targets(self, text, ctx, k=2):
        """The longest run of short declaratives first (it names the sentences to edit), then the measure findings by
        size: a share alone does not say which sentences to change."""
        F = [f for f in self.score(text, ctx)["findings"] if abs(f["z"]) >= self.fire_z]
        runs = sorted((f for f in F if f["key"].startswith("short_flat_run_at:")), key=lambda f: -f["z"])
        rest = sorted((f for f in F if not f["key"].startswith("short_flat_run_at:")), key=lambda f: -abs(f["z"]))
        order = runs[:1] + rest + runs[1:]
        return [self.target_for(f, text, ctx) for f in order[:k]]

    def target_for(self, f, text, ctx):
        k = f["key"]
        if k.startswith("short_flat_run_at:"):
            msg = ("these %d sentences are all short declaratives (%s words): \"%s\". Combine two of them where they "
                   "share a subject, a cause or a contrast, or fold one into its neighbour as a clause; keep every claim, "
                   "number and qualifier" % (len(f["words"]), ", ".join(map(str, f["words"])), f["span"]))
        elif k == "short_declarative_share":
            msg = ("%.0f percent of the sentences are declaratives of %d words or fewer (human papers: %.0f percent). Join "
                   "a short sentence to its neighbour where they share a subject or a reason; keep every claim"
                   % (100 * f["value"], sm.SHORT_WORDS, 100 * f["human"]))
        elif k == "imperative_share":
            msg = ("%s imperative sentences than human papers (%.1f percent here, %.1f percent there). Human authors "
                   "address the reader with an occasional \"Note that\", \"Consider\" or \"Let\"; use one only where it fits"
                   % ("fewer" if f["direction"] == "too_low" else "more", 100 * f["value"], 100 * f["human"]))
        else:
            msg = ("%s: %.1f percent here, %.1f percent in human papers (%s)" % (k.replace("_", " "), 100 * f["value"],
                   100 * f["human"], f["direction"].replace("_", " ")))
        return {"artifact": self.name, "key": k, "direction": f["direction"], "priority": min(abs(f["z"]), 5),
                "text": "sentence mood: " + msg, "before": f.get("span"), "after": []}

    def met(self, target, old_text, new_text, ctx):
        if target["key"].startswith("short_flat_run_at:"):
            span = target.get("before") or ""
            return not any(f.get("span") == span for f in self.score(new_text, ctx)["findings"])
        return super().met(target, old_text, new_text, ctx)
