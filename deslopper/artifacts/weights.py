"""Detector-free selection weights for best-of-N.

The suite score that chooses among candidate rewrites combines every artifact's distance from the human reference.
How much each artifact counts is set from held-out text, using independent held-out human-reference evidence:
  1. score held-out human passages and held-out contrast passages (known or suspected model-written) with every
     artifact (passage distance, no cap);
  2. for each artifact, the separation is the AUC: the probability that a random contrast passage has a larger distance
     than a random human passage (0.5 = no separation). A paper-level bootstrap gives a 95 percent interval;
  3. weight = 2 x AUC - 1 when the interval's lower end is above 0.5, else 0; each distance is divided by its SD on the
     held-out human passages so artifacts are on one scale;
  4. selection score = - sum(weight x distance / SD) / sum(weight). Higher = closer to the human reference. The
     targets-met term of the round-1 score is not used: following instructions is not the same as reading like the
     human papers.
A 2-fold check splits the held-out papers in two, fits on one half and reports the AUC of the combined score on the
other, so the reported separation is not measured on the passages that set the weights.
"""
import json
import math
import random


def auc(pos, neg):
    """P(pos > neg) + 0.5 P(tie), by ranks."""
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    i, ranks = 0, []
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]: j += 1
        avg = (i + 1 + j) / 2
        for k in range(i, j): ranks.append((avg, allv[k][1]))
        i = j
    sr = sum(a for a, s in ranks if s == 1)
    n1, n0 = len(pos), len(neg)
    return (sr - n1 * (n1 + 1) / 2) / max(1, n1 * n0)


def _sd(xs):
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1))


def fit(rows, names, n_boot=1000, seed=20261204):
    """rows: [{"paper", "side": human|contrast, "dist": {artifact: distance}}]. Returns per-artifact separation and
    weights."""
    rng = random.Random(seed)
    papers = {s: sorted({r["paper"] for r in rows if r["side"] == s}) for s in ("human", "contrast")}
    by = {p: [r for r in rows if r["paper"] == p] for p in papers["human"] + papers["contrast"]}
    out = {}
    for a in names:
        hum = [r["dist"][a] for r in rows if r["side"] == "human"]; con = [r["dist"][a] for r in rows if r["side"] == "contrast"]
        point = auc(con, hum); bs = []
        for _ in range(n_boot):
            hp = [rng.choice(papers["human"]) for _ in papers["human"]]; cp = [rng.choice(papers["contrast"]) for _ in papers["contrast"]]
            bs.append(auc([r["dist"][a] for p in cp for r in by[p]], [r["dist"][a] for p in hp for r in by[p]]))
        bs.sort(); lo, hi = bs[int(0.025 * n_boot)], bs[int(0.975 * n_boot) - 1]
        sd = _sd(hum) or 1.0
        out[a] = {"auc": round(point, 3), "auc_ci95": [round(lo, 3), round(hi, 3)], "human_sd": sd,
                  "human_mean": sum(hum) / len(hum), "contrast_mean": sum(con) / len(con),
                  "weight": round(2 * point - 1, 3) if lo > 0.5 else 0.0}
    return out


def score(dist, weights):
    W = sum(w["weight"] for w in weights.values())
    if W <= 0: return 0.0
    return -sum(w["weight"] * dist.get(a, 0.0) / w["human_sd"] for a, w in weights.items()) / W


def cross_check(rows, names, seed=20261204):
    """2-fold by paper: fit on one half, AUC of the combined score (contrast more distant) on the other half."""
    rng = random.Random(seed)
    res = []
    ps = {s: sorted({r["paper"] for r in rows if r["side"] == s}) for s in ("human", "contrast")}
    for s in ps: rng.shuffle(ps[s])
    folds = [{p for s in ps for p in ps[s][0::2]}, {p for s in ps for p in ps[s][1::2]}]
    for k in (0, 1):
        tr = [r for r in rows if r["paper"] in folds[k]]; te = [r for r in rows if r["paper"] in folds[1 - k]]
        w = fit(tr, names, n_boot=300, seed=seed + k)
        sc = lambda r: -score(r["dist"], w)
        res.append({"train_fold": k, "weighted_auc_on_other_fold": round(auc([sc(r) for r in te if r["side"] == "contrast"], [sc(r) for r in te if r["side"] == "human"]), 3),
                    "equal_capped_auc_on_other_fold": round(auc([sum(min(3, v) for v in r["dist"].values()) for r in te if r["side"] == "contrast"],
                                                                 [sum(min(3, v) for v in r["dist"].values()) for r in te if r["side"] == "human"]), 3),
                    "artifacts_with_weight": sorted(a for a, v in w.items() if v["weight"] > 0)})
    return res


def save(path, weights, meta):
    with open(path, "x", encoding="utf-8") as f:
        json.dump({"meta": meta, "weights": weights}, f, indent=1)


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["weights"]
