"""Era lexicon: words, phrases and sentence openers whose rate changed between an earlier and a later period beyond
the change between two earlier periods (drift), and the alternatives earlier authors used in the same word slot.

Findings on a passage:
  use:<term>      a risen term the passage uses (instruction: use it less, with the earlier alternatives);
  restore:<term>  a fallen term that earlier human passages of this length use about once or more and this passage
                  does not (instruction: where it fits, use the earlier habit).
Terms that contain a word the preservation contract counts (negation, modality, evidence, causality, agency,
commitment) are never targets, because the contract would reject the edit.
Distance: risen-term uses per 100 words above the human level plus fallen-term uses below it, each in human SD.
"""
import json
import math
import os
import re
from collections import Counter, defaultdict

import numpy as np

from .. import Artifact, register, chunks, sentences, words, BUNDLED
from ..common import ngrams, openers, logodds, chunk_stats, contract_words, touches_contract, FUNC

TOPIC_OR_DISCLOSURE = re.compile(r"\b(llms?|ai|gpt|claude|gemini|chatgpt|agents?|agentic|foundation models?|large language models?|"
                                 r"generative ai|responsibility|tools?|prompts?|prompting|benchmark|benchmarks|instruction)\b")
TYPES = {"w": 1, "b": 2, "t": 3, "o1": 1, "o2": 2}


def _uses(term, typ, text, low=None):
    if typ in ("o1", "o2"):
        q = term.split(); n = 0
        for s in sentences(text):
            ws = [w.lower() for w in re.findall(r"[A-Za-z]+|,", s)]
            if ws[:len(q)] == q: n += 1
        return n
    low = low if low is not None else " ".join(text.lower().split())
    return len(re.findall(r"(?<![\w-])%s(?![\w-])" % re.escape(term).replace("\\ ", "\\s+"), low))


def term_counts(text):
    """(type, term) -> uses, counted once per passage. Words and phrases: lowercased alphabetic runs that do not
    cross punctuation; a hyphenated compound breaks a run and is not counted ("matched-estimator" is a term, not a
    use of "matched"). Openers: first one and two tokens of each sentence (a comma counts as a token)."""
    c = Counter()
    for seg in re.split(r"[^a-z' \-]+", " ".join(text.lower().split())):
        run = []
        for tok in seg.split() + ["-"]:
            if re.fullmatch(r"[a-z]+(?:'[a-z]+)?", tok):
                run.append(tok); continue
            for n in (1, 2, 3):
                for i in range(len(run) - n + 1): c[("w" if n == 1 else "b" if n == 2 else "t", " ".join(run[i:i + n]))] += 1
            run = []
    for s in sentences(text):
        ws = [w.lower() for w in re.findall(r"[A-Za-z]+|,", s)]
        if ws and re.match(r"[A-Za-z]", s):
            c[("o1", ws[0])] += 1
            if len(ws) > 1: c[("o2", ws[0] + " " + ws[1])] += 1
    return c


def _load_fn(rose, fell):
    R = [(t["type"], t["term"]) for t in rose]; F = [(t["type"], t["term"]) for t in fell]
    def fn(ch):
        w = max(1, len(words(ch))); c = term_counts(ch)
        return {"rose_per_100w": 100 * sum(c[k] for k in R) / w, "fell_per_100w": 100 * sum(c[k] for k in F) / w}
    return fn


@register
class EraLexicon(Artifact):
    name = "era_lexicon"
    library = "counting; Monroe et al. (2008) log-odds; drift baseline as in Kobak et al. (2025)"
    description = ("words, 2- and 3-word phrases and sentence openers that rose or fell from the earlier periods to the "
                   "latest beyond the drift between the earlier periods, with earlier alternatives in the same slot")
    NEEDS = {"human"}
    fire_z = 0.5

    def __init__(self, data=None):
        super().__init__(data); self._cw = None; self.examples = {}

    @classmethod
    def load(cls, path):
        a = super().load(path)
        ex = path[:-5] + "_examples_EFS_ONLY.jsonl"
        if os.path.exists(ex):
            for l in open(ex, encoding="utf-8"):
                e = json.loads(l); a.examples[(e["type"], e["term"])] = e
        return a

    # ------------------------------------------------------------ build
    def build(self, docs, outdir, eras=None, min_docs=10, **kw):
        """eras: (old, mid, new) labels of human documents. Without eras, contrast documents play the role of the new
        period and there is no drift baseline (the threshold is then on the contrast z alone)."""
        hum = [d for d in docs if d["side"] == "human"]
        if eras:
            old, mid, new = eras
            A = [d for d in hum if d.get("era") == new]; Bm = [d for d in hum if d.get("era") == mid]; O = [d for d in hum if d.get("era") == old]
            pre = Bm + O
        else:
            A = [d for d in docs if d["side"] == "contrast"]; Bm = hum; O = []; pre = hum
        if not A or not Bm: raise ValueError("era_lexicon needs documents of the latest period (or contrast) and earlier human documents")
        fields = sorted({d.get("field") or "all" for d in A + Bm + O})
        terms = []
        for T, n in TYPES.items():
            cnt = (lambda t, n=n: ngrams(t, n)) if T in ("w", "b", "t") else (lambda t, n=n: _op(t, n))
            C = {}
            for grp, ds in (("new", A), ("mid", Bm), ("old", O)):
                for f in fields:
                    c, dcount, ndoc, tot = Counter(), Counter(), 0, 0
                    for d in ds:
                        if (d.get("field") or "all") != f: continue
                        x = cnt(d["text"]); c.update(x); dcount.update(x.keys()); ndoc += 1; tot += sum(x.values())
                    C[(grp, f)] = (c, dcount, ndoc, tot)
            df = Counter()
            for (g, f), (c, dc, nd, tot) in C.items(): df.update(dc)
            vocab = [v for v, k in df.items() if k >= min_docs]
            vi = {v: i for i, v in enumerate(vocab)}
            def vec(g, f, which=0):
                c = C[(g, f)][which]; a = np.zeros(len(vocab))
                for v, k in c.items():
                    if v in vi: a[vi[v]] = k
                return a
            pooled = sum(vec(g, f) for g in ("new", "mid", "old") for f in fields if C[(g, f)][2])
            share = pooled / max(1.0, pooled.sum())
            exc, up, dn, zc, zd, shx = [], 0, 0, [], [], []
            per_field = []
            for f in fields:
                if not C[("new", f)][2] or not C[("mid", f)][2]: continue
                dN, zN = logodds(vec("new", f), vec("mid", f), C[("new", f)][3], C[("mid", f)][3], share)
                if O and C[("old", f)][2]:
                    dD, zD = logodds(vec("mid", f), vec("old", f), C[("mid", f)][3], C[("old", f)][3], share)
                    sD = vec("mid", f, 1) / C[("mid", f)][2] - vec("old", f, 1) / C[("old", f)][2]
                else:
                    dD, zD, sD = np.zeros(len(vocab)), np.zeros(len(vocab)), np.zeros(len(vocab))
                sN = vec("new", f, 1) / C[("new", f)][2] - vec("mid", f, 1) / C[("mid", f)][2]
                per_field.append((dN - dD, zN, zD, sN - sD, dN))
            if not per_field: continue
            ex = np.mean([p[0] for p in per_field], 0); zn = np.mean([p[1] for p in per_field], 0) * math.sqrt(len(per_field))
            zdr = np.mean([p[2] for p in per_field], 0) * math.sqrt(len(per_field)); sh = np.mean([p[3] for p in per_field], 0)
            ups = np.sum([p[4] > 0 for p in per_field], 0); dns = np.sum([p[4] < 0 for p in per_field], 0)
            need = max(1, int(math.ceil(len(per_field) * 5 / 6)))
            totN = sum(C[("new", f)][3] for f in fields); totP = sum(C[(g, f)][3] for g in ("mid", "old") for f in fields)
            cN = sum(vec("new", f) for f in fields); cP = sum(vec(g, f) for g in ("mid", "old") for f in fields)
            for v, i in vi.items():
                rose = ex[i] > 0 and zn[i] >= 3 and ups[i] >= need and sh[i] > 0 and zdr[i] < 2
                fell = ex[i] < 0 and zn[i] <= -3 and dns[i] >= need and sh[i] < 0 and zdr[i] > -2
                if rose or fell:
                    terms.append({"type": T, "term": v, "status": "rose" if rose else "fell", "excess_logodds": float(ex[i]),
                                  "per_million_pre": 1e6 * cP[i] / max(1, totP), "per_million_new": 1e6 * cN[i] / max(1, totN),
                                  "fields_same_direction": int(ups[i] if rose else dns[i]), "alternatives": []})
        alts, examples = _alternatives([t for t in terms if t["status"] == "rose"], [d["text"] for d in A], [d["text"] for d in pre])
        for t in terms:
            t["alternatives"] = alts.get((t["type"], t["term"]), [])
        data = {"terms": terms}
        self.data = data
        rose, fell = self._lists()
        stats, n = chunk_stats([d["text"] for d in pre], _load_fn(rose, fell))
        data["human_chunk_stats"] = stats
        meta = {"eras": eras, "fields": fields, "docs_new": len(A), "docs_pre": len(pre), "human_chunks": n,
                "rose": sum(t["status"] == "rose" for t in terms), "fell": sum(t["status"] == "fell" for t in terms),
                "note": "no bootstrap in the rebuild; the bundled artifact used 500 paper-level bootstrap draws"}
        p = self.write(outdir, data, meta)
        with open(p[:-5] + "_examples_EFS_ONLY.jsonl", "x", encoding="utf-8") as f:
            for e in examples: f.write(json.dumps(e, ensure_ascii=False) + "\n")
        return p

    # ------------------------------------------------------------ use
    def _lists(self):
        T = self.data["terms"]
        rose = [t for t in T if t["status"] == "rose" and t["type"] in TYPES and not TOPIC_OR_DISCLOSURE.search(t["term"])
                and t.get("per_million_new", 0) >= 30 and t.get("confirmed", True)]
        fell = [t for t in T if t["status"] == "fell" and t["type"] in TYPES and t.get("per_million_pre", 0) >= 30]
        return rose, fell

    def score(self, text, ctx):
        if self._cw is None: self._cw = contract_words()
        rose, fell = self._lists()
        prot = {x for p in ctx.get("protected", ()) for x in re.split(r"[\s\-]+", p.lower()) if x}
        w = max(1, len(words(text))); ns = max(1, len(sentences(text))); cnt = term_counts(text)
        F, up, down = [], 0, 0
        for t in rose:
            n = cnt[(t["type"], t["term"])]
            if not n: continue
            up += n
            if touches_contract(t["term"], self._cw): continue
            if t["type"] in ("w", "b", "t") and any(x in prot for x in t["term"].split() if x not in FUNC): continue
            lrr = math.log((t["per_million_new"] + 1) / (t["per_million_pre"] + 1))
            F.append({"key": "use:%s:%s" % (t["type"], t["term"]), "term": t["term"], "type": t["type"], "uses": n,
                      "z": n * lrr, "direction": "too_high", "rate_ratio": math.exp(lrr), "alternatives": t["alternatives"]})
        for t in fell:
            n = cnt[(t["type"], t["term"])]
            down += n
            den = ns if t["type"] in ("o1", "o2") else w
            exp = t["per_million_pre"] * den / 1e6
            if exp < 0.7 or n >= exp / 2 or touches_contract(t["term"], self._cw): continue
            if t["type"] == "w" and t["term"] in FUNC: continue   # single function words are the Delta artifact's job
            F.append({"key": "restore:%s:%s" % (t["type"], t["term"]), "term": t["term"], "type": t["type"], "uses": n,
                      "z": -(exp - n) / math.sqrt(exp), "direction": "too_low", "expected": exp})
        # one finding per habit: drop a term whose content words overlap a stronger kept term
        F.sort(key=lambda f: -abs(f["z"])); kept = []
        for f in F:
            q = set(f["term"].split()) - FUNC
            if any(q and q & (set(k["term"].split()) - FUNC) for k in kept): continue
            kept.append(f)
        st = self.data.get("human_chunk_stats", {})
        r = st.get("rose_per_100w", {"mean": 0, "sd": 1}); fl = st.get("fell_per_100w", {"mean": 0, "sd": 1})
        ru, fu = 100 * up / w, 100 * down / w
        dist = max(0.0, (ru - r["mean"]) / max(r["sd"], 1e-6)) + max(0.0, (fl["mean"] - fu) / max(fl["sd"], 1e-6))
        return {"distance": dist, "findings": kept, "rose_per_100w": ru, "fell_per_100w": fu}

    def target_for(self, f, text, ctx):
        label = {"o1": "sentence opening", "o2": "sentence opening"}.get(f["type"], "wording")
        ex = self.examples.get((f["type"], f["term"])) or (ctx.get("era_examples") or {}).get((f["type"], f["term"]), {})
        if f["direction"] == "too_high":
            alts = [a["alternative"] for a in f["alternatives"] if _useful(f["term"], a)][:3]
            after = [e["sentence"] for e in ex.get("after_pre2023", []) if e["alternative"] in alts][:2]
            return {"artifact": self.name, "key": f["key"], "direction": f["direction"], "priority": min(abs(f["z"]), 5),
                    "text": "%s \"%s\" (%d use(s) here) is %.1f times more common in the latest papers than in the earlier "
                            "human papers. Earlier authors wrote in the same place: %s." % (
                                label, f["term"], f["uses"], f["rate_ratio"], ", ".join('"%s"' % a for a in alts) or
                                "no single replacement; reword the sentence"),
                    "before": (ex.get("before_2026") or {}).get("sentence"), "after": after}
        return {"artifact": self.name, "key": f["key"], "direction": f["direction"], "priority": min(abs(f["z"]), 5),
                "text": "%s \"%s\": earlier human passages of this length use it about %.1f times; this one %d. Where it "
                        "fits the content, use this earlier habit (do not force it)." % (label, f["term"], f["expected"], f["uses"]),
                "before": None, "after": []}

    def met(self, target, old_text, new_text, ctx):
        typ, term = target["key"].split(":", 2)[1:]
        a, b = term_counts(old_text)[(typ, term)], term_counts(new_text)[(typ, term)]
        return b < a if target["direction"] == "too_high" else b > a


def _op(text, n):
    out = Counter()
    for s in sentences(text):
        ws = [w.lower() for w in re.findall(r"[A-Za-z]+|,", s)]
        if len(ws) >= n and re.match(r"[A-Za-z]", s): out[" ".join(ws[:n])] += 1
    return out


def _useful(term, alt):
    a = alt["alternative"]
    if a == "(delete)": return True
    if not re.fullmatch(r"[a-z]+(?: [a-z]+)*", a) or alt.get("lift", 0) < 5: return False
    if set(term.split()) <= FUNC: return True
    return a.split()[0] not in FUNC and (len(term.split()) > 1 or len(a.split()) == 1)


def _alternatives(rose, new_texts, pre_texts, max_frames=60):
    """What earlier authors wrote in the same slot (previous token ___ next token), scored by frame frequency and lift;
    see era_lexicon_20261204/alternatives.py v2 for the method as run on the bundled data."""
    def toks(t):
        out = []
        for s in sentences(t):
            out.append("<s>"); out += [x.lower() for x in re.findall(r"[A-Za-z]+|[;:,()]", s)]
        return out
    Q = {(t["type"], t["term"]): (("<s>",) + tuple(t["term"].split())) if t["type"] in ("o1", "o2") else tuple(t["term"].split()) for t in rose}
    first = defaultdict(list)
    for k, q in Q.items(): first[q[0]].append((k, q))
    frames, before = defaultdict(Counter), {}
    for t in new_texts:
        s = toks(t)
        for i, x in enumerate(s):
            for k, q in first.get(x, ()):
                L = len(q)
                if tuple(s[i:i + L]) != q or i + L >= len(s): continue
                left = "<s>" if k[0] in ("o1", "o2") else (s[i - 1] if i else None)
                if left is None or s[i + L] == "<s>": continue
                frames[k][(left, s[i + L])] += 1
                if k not in before:
                    a = max([j for j in range(max(0, i - 50), i + 1) if s[j] == "<s>"] or [0])
                    b = min([j for j in range(i + 1, min(len(s), i + 60)) if s[j] == "<s>"] or [min(len(s), i + 40)])
                    before[k] = " ".join(y for y in s[a:b] if y != "<s>")
    keep = {k: dict(c.most_common(max_frames)) for k, c in frames.items()}
    need = defaultdict(set)
    for k, fr in keep.items():
        for (l, r) in fr: need[l].add(r)
    fill, exs = defaultdict(Counter), {}
    for t in pre_texts:
        s = toks(t)
        for i, x in enumerate(s):
            rs = need.get(x)
            if not rs: continue
            for L in range(0, 4):
                j = i + 1 + L
                if j >= len(s) or "<s>" in s[i + 1:j]: break
                if s[j] in rs:
                    g = " ".join(s[i + 1:j]); fill[(x, s[j])][g] += 1
                    if (x, s[j], g) not in exs:
                        a = max([q for q in range(max(0, i - 50), i + 1) if s[q] == "<s>"] or [0])
                        b = min([q for q in range(j, min(len(s), j + 60)) if s[q] == "<s>"] or [min(len(s), j + 40)])
                        exs[(x, s[j], g)] = " ".join(y for y in s[a:b] if y != "<s>")
    bg = Counter()
    for fr in keep.values():
        for f in fr:
            c = fill.get(f)
            if c:
                cn = sum(c.values())
                for g, m in c.items(): bg[g] += m / cn
    bgt = sum(bg.values()) or 1.0
    rose_terms = {t["term"] for t in rose}
    out, examples = {}, []
    for k, fr in keep.items():
        tot = sum(fr.values()); sc, seen, nf, best = Counter(), Counter(), Counter(), {}
        term = " ".join(Q[k][1:] if k[0] in ("o1", "o2") else Q[k])
        for f, n in fr.items():
            c = fill.get(f)
            if not c: continue
            cn = sum(c.values())
            for g, m in c.items():
                if g == term or g in rose_terms: continue
                v = (n / tot) * (m / cn); sc[g] += v; seen[g] += m; nf[g] += 1
                if v > best.get(g, (0, None))[0]: best[g] = (v, f)
        st = sum(sc.values()) or 1.0; alts = []
        for g, v in sc.most_common():
            lift = (v / st) / (bg[g] / bgt) if bg.get(g) else 0
            if nf[g] >= 3 and seen[g] >= 5 and lift >= 2 and g:
                alts.append({"alternative": g, "score": round(v, 4), "pre2023_count": seen[g], "frames": nf[g], "lift": round(lift, 2)})
            if len(alts) >= 6: break
        out[k] = alts
        examples.append({"type": k[0], "term": k[1], "before_2026": {"sentence": before.get(k)},
                         "after_pre2023": [{"alternative": a["alternative"], "sentence": exs.get((best[a["alternative"]][1][0], best[a["alternative"]][1][1], a["alternative"]))}
                                           for a in alts if a["alternative"] in best]})
    return out, examples
