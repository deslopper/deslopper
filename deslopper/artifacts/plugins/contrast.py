"""Contrast artifacts: built from human reference text and contrast text (known or suspected model-written, or the
latest period). TF-IDF keyness, collocations (PMI) and part-of-speech templates."""
import math
import re
from collections import Counter

import numpy as np

from .. import Artifact, register, sentences, words, capped
from ..common import keyness, ngrams, chunk_stats, contract_words, touches_contract, count_z, FUNC, is_model_name


def _sides(docs, eras=None):
    if eras:
        old, mid, new = eras
        A = [d["text"] for d in docs if d.get("era") == new]; Bs = [d["text"] for d in docs if d.get("era") in (old, mid) and d["side"] == "human"]
    else:
        A = [d["text"] for d in docs if d["side"] == "contrast"]; Bs = [d["text"] for d in docs if d["side"] == "human"]
    if not A or not Bs: raise ValueError("needs contrast documents (or eras) and human documents")
    return A, Bs


def _prot_parts(ctx):
    return {x for p in ctx.get("protected", ()) for x in re.split(r"[\s\-]+", p.lower()) if x}


# ---------------------------------------------------------------- TF-IDF keyness
@register
class TfidfKeyness(Artifact):
    name = "tfidf_keyness"
    library = "counting; TF-IDF with IDF from the human reference; Monroe et al. (2008) log-odds contrast vs human"
    description = ("words of the passage ranked by term frequency x human-reference IDF, kept when the contrast corpus "
                   "uses them more than the human reference (log-odds z of at least 3, in at least 5 contrast documents)")
    NEEDS = {"human", "contrast"}
    fire_z = 1.0

    def build(self, docs, outdir, eras=None, z_min=3.0, **kw):
        A, Bs = _sides(docs, eras)
        rows = keyness(A, Bs, lambda t: Counter(words(t)))
        df = Counter()
        for t in Bs: df.update(set(words(t)))
        N = len(Bs)
        keep = {r["term"]: {"z": r["z"], "idf": math.log((N + 1) / (df[r["term"]] + 1)) + 1, "ratio": (r["per_million_a"] + 1) / (r["per_million_b"] + 1)}
                for r in rows if r["z"] >= z_min and r["docs_a"] >= 5 and len(r["term"]) > 2}
        self.data = {"terms": keep}
        st, n = chunk_stats(Bs, lambda c: {"load": self._load(c)})
        self.data["human_chunk_stats"] = st
        return self.write(outdir, self.data, {"contrast_docs": len(A), "human_docs": len(Bs), "terms": len(keep), "human_chunks": n})

    def _load(self, text):
        ws = words(text); n = max(1, len(ws)); T = self.data["terms"]
        return 100 * sum(T[w]["idf"] * min(T[w]["z"], 10) / 10 for w in ws if w in T) / n

    def score(self, text, ctx):
        T = self.data["terms"]; prot = _prot_parts(ctx); cw = ctx.setdefault("_cw", contract_words())
        nouns = set()
        if ctx.get("nlp") is not None:   # topic guard: nouns, proper nouns and numbers carry subject, not style
            nouns = {t.lower_ for t in ctx["nlp"](text) if t.pos_ in ("NOUN", "PROPN", "NUM")}
        tf = Counter(w for w in words(text) if w in T and w not in nouns and (ctx.get('ih_calibrated') or not is_model_name(w)))
        F = [{"key": w, "z": n * T[w]["idf"] * min(T[w]["z"], 10) / 10 / 2, "direction": "too_high", "uses": n,
              "tfidf": n * T[w]["idf"], "logodds_z": T[w]["z"], "ratio": T[w]["ratio"]}
             for w, n in tf.items() if w not in prot and w not in FUNC and not touches_contract(w, cw)]
        st = self.data["human_chunk_stats"]["load"]
        return {"distance": max(0.0, (self._load(text) - st["mean"]) / max(st["sd"], 1e-6)), "findings": F}

    def target_for(self, f, text, ctx):
        return {"artifact": self.name, "key": f["key"], "direction": "too_high", "priority": min(abs(f["z"]), 5),
                "text": "word \"%s\" (%d use(s), TF-IDF %.1f): %.1f times more common in the contrast papers than in the human "
                        "reference; replace it with the plain word a pre-2023 author would use, or restructure" % (
                            f["key"], f["uses"], f["tfidf"], f["ratio"]), "before": None, "after": []}

    def met(self, target, old_text, new_text, ctx):
        return Counter(words(new_text))[target["key"]] < Counter(words(old_text))[target["key"]]


# ---------------------------------------------------------------- collocations
@register
class Collocations(Artifact):
    name = "collocations"
    library = "counting; pointwise mutual information (Church and Hanks 1990) and log-odds contrast vs human"
    description = "two-word collocations (PMI of at least 3 in the contrast corpus) that the contrast corpus uses more than the human reference"
    NEEDS = {"human", "contrast"}
    fire_z = 0.5

    def build(self, docs, outdir, eras=None, **kw):
        A, Bs = _sides(docs, eras)
        rows = keyness(A, Bs, lambda t: ngrams(t, 2))
        uni = Counter(); big = Counter()
        for t in A: uni.update(words(t)); big.update(ngrams(t, 2))
        U, Bt = sum(uni.values()), sum(big.values())
        keep = {}
        for r in rows:
            a, b = r["term"].split()
            if r["z"] < 3 or r["docs_a"] < 5 or (a in FUNC and b in FUNC) or not uni[a] or not uni[b]: continue
            pmi = math.log2((big[r["term"]] / Bt) / ((uni[a] / U) * (uni[b] / U)))
            if pmi >= 3: keep[r["term"]] = {"pmi": pmi, "z": r["z"], "ratio": (r["per_million_a"] + 1) / (r["per_million_b"] + 1)}
        self.data = {"terms": keep}
        st, n = chunk_stats(Bs, lambda c: {"per_100w": self._rate(c)})
        self.data["human_chunk_stats"] = st
        return self.write(outdir, self.data, {"contrast_docs": len(A), "human_docs": len(Bs), "collocations": len(keep), "human_chunks": n})

    def _rate(self, text):
        c = ngrams(text, 2); return 100 * sum(n for g, n in c.items() if g in self.data["terms"]) / max(1, len(words(text)))

    def score(self, text, ctx):
        T = self.data["terms"]; prot = _prot_parts(ctx); cw = ctx.setdefault("_cw", contract_words())
        F = [{"key": g, "z": n * math.log(T[g]["ratio"]), "direction": "too_high", "uses": n, "pmi": T[g]["pmi"], "ratio": T[g]["ratio"]}
             for g, n in ngrams(text, 2).items() if g in T and not touches_contract(g, cw)
             and not any(x in prot for x in g.split() if x not in FUNC) and (ctx.get('ih_calibrated') or not is_model_name(g))]
        st = self.data["human_chunk_stats"]["per_100w"]
        return {"distance": max(0.0, (self._rate(text) - st["mean"]) / max(st["sd"], 1e-6)), "findings": F}

    def target_for(self, f, text, ctx):
        alts = [a["alternative"] for a in (ctx.get("era_alternatives") or {}).get(f["key"], [])][:3]
        return {"artifact": self.name, "key": f["key"], "direction": "too_high", "priority": min(abs(f["z"]), 5),
                "text": "collocation \"%s\" (%d use(s), PMI %.1f): %.1f times more common in the contrast papers; %s" % (
                    f["key"], f["uses"], f["pmi"], f["ratio"], ("earlier authors wrote: " + ", ".join('"%s"' % a for a in alts)) if alts
                    else "reword it"), "before": None, "after": []}

    def met(self, target, old_text, new_text, ctx):
        return ngrams(new_text, 2)[target["key"]] < ngrams(old_text, 2)[target["key"]]


# ---------------------------------------------------------------- part-of-speech templates
# names, hyphenated compounds, numbers and symbols carry subject matter and extraction residue, not syntax style
SKIP_TAGS = {"NNP", "NNPS", "HYPH", "CD", "SYM", "NFP", "-LRB-", "-RRB-", "XX", "ADD", "LS", "``", "''", "$"}
def _tags(text, nlp):
    out = []
    for s in nlp(" ".join(text.split())).sents:
        out.append([(t.tag_, t.text, t.idx) for t in s if not t.is_space])
    return out


def _template_counts(text, nlp):
    c, spans = Counter(), {}
    for s in _tags(text, nlp):
        tg = [x[0] for x in s]
        for n in (3, 4):
            for i in range(len(tg) - n + 1):
                k = " ".join(tg[i:i + n]); c[k] += 1
                spans.setdefault(k, []).append(" ".join(x[1] for x in s[i:i + n]))
    return c, spans


@register
class PosTemplates(Artifact):
    name = "pos_templates"
    library = "spaCy en_core_web_sm tags; syntactic templates as in Shaib et al. (2024); log-odds contrast"
    description = "part-of-speech 3- and 4-grams used more in the contrast (or latest) corpus than in the human reference"
    NEEDS = {"human", "contrast"}
    fire_z = 1.5

    def build(self, docs, outdir, eras=None, nlp=None, z_min=4.0, **kw):
        A, Bs = _sides(docs, eras)
        if nlp is None:
            import spacy
            nlp = spacy.load("en_core_web_sm", exclude=["parser", "ner"]); nlp.enable_pipe("senter")
        nlp.max_length = 3_000_000
        cache = {}
        allt = list(dict.fromkeys(A + Bs))
        for t, doc in zip(allt, nlp.pipe([" ".join(x.split()) for x in allt], n_process=kw.get("n_process", 1), batch_size=4)):
            c = Counter()
            for s in doc.sents:
                tg = [x.tag_ for x in s if not x.is_space]
                for n in (3, 4):
                    for i in range(len(tg) - n + 1): c[" ".join(tg[i:i + n])] += 1
            cache[t] = c
        cnt = cache.__getitem__
        rows = keyness(A, Bs, cnt)
        per_doc = [cnt(t) for t in Bs]
        keep = {}
        for r in rows:
            if r["z"] < z_min or r["docs_a"] < 10 or r["per_million_a"] < 1.5 * r["per_million_b"]: continue
            if set(r["term"].split()) & SKIP_TAGS: continue
            rates = np.array([d.get(r["term"], 0) / max(1, sum(d.values())) for d in per_doc])
            keep[r["term"]] = {"rate_mean": float(rates.mean()), "rate_sd": float(rates.std(ddof=1)),
                               "ratio": (r["per_million_a"] + 1) / (r["per_million_b"] + 1)}
        return self.write(outdir, {"templates": keep}, {"contrast_docs": len(A), "human_docs": len(Bs), "templates": len(keep)})

    def score(self, text, ctx):
        nlp = ctx.get("nlp")
        if nlp is None:
            nlp = ctx["analyzer"].engine.nlp
        T = self.data["templates"]; prot = _prot_parts(ctx)
        c, spans = _template_counts(text, nlp); n = max(1, sum(c.values()))
        F, excess = [], 0.0
        for k, v in c.items():
            if k not in T or set(k.split()) & SKIP_TAGS: continue
            z = count_z(v, T[k]["rate_mean"], n, T[k]["rate_sd"])
            free = [s for s in spans[k] if not all(w.lower() in prot or w.lower() in FUNC or not w.isalpha() for w in s.split())]
            if z > 0: excess += min(z, 3)
            if not free: continue
            F.append({"key": k, "z": z, "direction": "too_high", "uses": v, "spans": free[:3], "ratio": T[k]["ratio"]})
        return {"distance": excess / max(1, len(sentences(text))), "findings": F}

    def target_for(self, f, text, ctx):
        return {"artifact": self.name, "key": f["key"], "direction": "too_high", "priority": min(abs(f["z"]), 5) * 0.5,
                "text": "word-class pattern %s (%d time(s), %.1f times more common in the contrast papers), for example %s: "
                        "build some of these phrases differently (for example a prepositional phrase or a relative clause "
                        "instead of a stacked or hyphenated modifier), keeping every technical term" % (
                            f["key"], f["uses"], f["ratio"], "; ".join('"%s"' % s for s in f["spans"])), "before": None, "after": []}
