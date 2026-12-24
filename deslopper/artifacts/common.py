"""Shared counting and scoring helpers for artifact plugins."""
import math
import re
from collections import Counter

import numpy as np

from . import WORD, chunks, sentences, words

FUNC = set("""a an the of to in on at by for from with as and or but nor so yet if than that this these those it its
is are was were be been being has have had do does did not no we our us they their he she his her which who whom whose
what when where while how why can could may might must shall should will would there here""".split())


# Model and product names carry subject matter: a paper about these systems must name them.
MODEL_NAME_RE = re.compile(r"^(?:claude|chatgpt|gpt|openai|anthropic|gemini|bard|llama|qwen|deepseek|gemma|mistral|mixtral|"
                           r"phi|olmo|falcon|vicuna|alpaca|copilot|codex|grok|kimi|glm|chatglm|ernie|cohere|bert|roberta|"
                           r"t5|opus|sonnet|haiku|llava|internlm|baichuan|yi|starcoder|codellama)(?:[-.]?\d[\w.]*)?$")
MODEL_PHRASES = {"claude code", "language model", "language models"}


def is_model_name(term):
    """True when a word or n-gram names a model or model product (topic, not style)."""
    t = term.lower().strip()
    return t in MODEL_PHRASES or any(MODEL_NAME_RE.match(x) for x in t.split())


def ngrams(text, n):
    """Lowercased word n-grams that do not cross punctuation or a sentence end."""
    out = Counter()
    for s in sentences(text):
        for run in re.split(r"[^A-Za-z' \-]+", s):
            ws = [w.lower() for w in WORD.findall(run)]
            for i in range(len(ws) - n + 1): out[" ".join(ws[i:i + n])] += 1
    return out


def openers(text, n=1):
    out = Counter()
    for s in sentences(text):
        ws = [w.lower() for w in WORD.findall(s)]
        if len(ws) >= n and re.match(r"[A-Za-z]", s): out[" ".join(ws[:n])] += 1
    return out


def logodds(ca, cb, na, nb, share):
    """Monroe, Colaresi and Quinn (2008) log-odds with an informative Dirichlet prior (shape: pooled share; strength:
    na + nb). Vectorised. Returns (delta, z); positive means more typical of a."""
    a0 = na + nb; aw = np.maximum(share * a0, 0.01)
    la = np.log((ca + aw) / (na + a0 - ca - aw)); lb = np.log((cb + aw) / (nb + a0 - cb - aw))
    d = la - lb
    return d, d / np.sqrt(1.0 / (ca + aw) + 1.0 / (cb + aw))


def keyness(docs_a, docs_b, counter, min_docs=5, top=None):
    """Terms more typical of docs_a than docs_b: log-odds z, rates, and document shares (second measure)."""
    ca, cb, da, db = Counter(), Counter(), Counter(), Counter()
    for t in docs_a:
        c = counter(t); ca.update(c); da.update(c.keys())
    for t in docs_b:
        c = counter(t); cb.update(c); db.update(c.keys())
    vocab = sorted(set(ca) | set(cb))
    A = np.array([ca[v] for v in vocab], float); Bv = np.array([cb[v] for v in vocab], float)
    na, nb = A.sum(), Bv.sum()
    share = (A + Bv) / max(1.0, na + nb)
    d, z = logodds(A, Bv, na, nb, share)
    rows = []
    for i, v in enumerate(vocab):
        rows.append({"term": v, "z": float(z[i]), "delta": float(d[i]), "count_a": int(A[i]), "count_b": int(Bv[i]),
                     "per_million_a": 1e6 * A[i] / max(1, na), "per_million_b": 1e6 * Bv[i] / max(1, nb),
                     "doc_share_a": da[v] / max(1, len(docs_a)), "doc_share_b": db[v] / max(1, len(docs_b)),
                     "docs_a": da[v], "docs_b": db[v]})
    return rows


def chunk_stats(texts, fn, size=120, max_chunks=20000):
    """Mean and SD of a per-chunk measurement dict fn(chunk) -> {key: value} over human chunks of about `size` words."""
    vals = {}
    n = 0
    texts = list(texts)
    per_doc = max(1, max_chunks // max(1, len(texts)))   # every document contributes, chunks spread over its length
    for t in texts:
        cs = chunks(t, size)
        if len(cs) > per_doc: cs = [cs[int(i * len(cs) / per_doc)] for i in range(per_doc)]
        for c in cs:
            for k, v in fn(c).items(): vals.setdefault(k, []).append(v)
            n += 1
    return {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "n": len(v)}
            for k, v in vals.items()}, n


def count_z(obs, rate, n, sd_rate=0.0):
    """Overdispersed count score: (obs - expected) / sqrt(Poisson variance + between-document variance)."""
    e = rate * n
    return (obs - e) / math.sqrt(max(1e-9, e + (sd_rate * n) ** 2 + 0.25))


def contract_words():
    """Every word or phrase the preservation contract counts (negation, modality, condition, causality, agency,
    commitment, logical sign). A target never asks the editor to add or remove one: the contract would reject it."""
    from ..preservation_contract import load_rules   # the contract module is the only reader of the rule files
    r = load_rules()["rules"]
    out = set()
    for cat in r["count_categories"].values():
        for ws in cat["classes"].values(): out |= {w.lower() for w in ws}
    return out


def touches_contract(term, cw):
    t = " %s " % term.lower()
    return any(" %s " % w in t for w in cw)
