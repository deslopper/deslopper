#!/usr/bin/env python3
"""Corpus contrast for (model, domain, task) tuples: TF-IDF and informative-prior log-odds.

Input: an iterable of (group, text). `group` is any hashable tuple label, for example
(model, domain, task) or ("human", domain, task). For each group the module reports the
terms that most distinguish it from all other text, with

* `tfidf`: mean TF-IDF weight of the term inside the group (scikit-learn), and
* `log_odds_z`: z-score of the Monroe, Colaresi and Quinn (2008) log-odds ratio with an
  informative Dirichlet prior from the whole corpus, group versus rest.

Only unigrams and bigrams of lowercase alphabetic tokens are counted. Groups with fewer
than `min_docs` documents are reported as `undefined` rather than estimated.
"""

import re
from collections import Counter, defaultdict

from .features_v5 import informative_dirichlet_log_odds

TOKEN_RE = re.compile(r"[a-z][a-z\-']+")


def ngrams(text, n_max=2):
    toks = TOKEN_RE.findall(text.lower())
    out = list(toks)
    if n_max >= 2:
        out += [f"{a} {b}" for a, b in zip(toks, toks[1:])]
    return out


def contrast(items, top_k=25, min_docs=2, min_count=2, n_max=2):
    groups = defaultdict(list)
    for g, t in items:
        groups[g].append(t or "")
    counts = {g: Counter(w for t in ts for w in ngrams(t, n_max)) for g, ts in groups.items()}
    background = Counter()
    for c in counts.values():
        background.update(c)
    result = {}
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        vec = TfidfVectorizer(lowercase=True, token_pattern=r"[a-z][a-z\-']+",
                              ngram_range=(1, n_max), min_df=1, sublinear_tf=True)
        labels, docs = [], []
        for g, ts in groups.items():
            for t in ts:
                labels.append(g)
                docs.append(t)
        mat = vec.fit_transform(docs)
        vocab = vec.get_feature_names_out()
        tfidf_ok = True
    except Exception as exc:  # scikit-learn missing: report, do not substitute zeros
        tfidf_ok, tfidf_err = False, repr(exc)
    for g, ts in groups.items():
        if len(ts) < min_docs:
            result[g] = {"status": f"undefined:fewer than {min_docs} documents", "terms": []}
            continue
        rest = background - counts[g]
        lo = informative_dirichlet_log_odds(counts[g], rest, prior_counts=background)
        keep = [(w, d, z) for w, (d, z) in lo.items() if counts[g].get(w, 0) >= min_count]
        keep.sort(key=lambda x: -x[2])
        tf = {}
        if tfidf_ok:
            rows = [i for i, lab in enumerate(labels) if lab == g]
            means = mat[rows].mean(axis=0).A1
            index = {w: i for i, w in enumerate(vocab)}
            tf = {w: float(means[index[w]]) for w, _, _ in keep[:top_k] if w in index}
        result[g] = {
            "status": "ok" if tfidf_ok else f"ok_log_odds_only:tfidf unavailable {tfidf_err}",
            "n_docs": len(ts),
            "n_tokens": sum(counts[g].values()),
            "terms": [{"term": w, "count": counts[g][w], "log_odds_delta": round(d, 4),
                       "log_odds_z": round(z, 3), "tfidf": tf.get(w)}
                      for w, d, z in keep[:top_k]],
        }
    return result
