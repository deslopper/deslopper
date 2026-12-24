"""Profile artifacts built only from human reference text: function-word Delta, punctuation and sentence length,
sentence openers. Each is estimated on human passages of about 120 words, so a z-score of a short passage compares it
with human passages of the same length."""
import math
import re
from collections import Counter

import numpy as np

from .. import Artifact, register, sentences, words, chunks, capped
from ..common import chunk_stats, contract_words, touches_contract, FUNC


def function_words():
    """Closed-class English words: the contract's function-word list plus the shared FUNC set and common
    prepositions, conjunctions, determiners, pronouns and auxiliaries (Mosteller and Wallace's kind of marker)."""
    from ...preservation_contract import load_rules
    fw = {w.lower() for w in load_rules()["rules"]["function_words"] if " " not in w}
    return fw | FUNC | set("""about above across after along among around before behind below beneath beside between beyond
during except inside into near off onto out outside over past since through throughout toward towards under until
upon within without whether either neither both each every all any some such same other another more most much many
few several own also only even just still then thus hence however therefore here there where when why how what which
who whom whose because although though unless while whereas once one two first""".split())


# ---------------------------------------------------------------- Burrows Delta over the most frequent words
@register
class FunctionWordDelta(Artifact):
    name = "function_word_delta"
    library = "counting; Burrows (2002) Delta over the most frequent words; Mosteller and Wallace (1963) function words"
    description = ("rates of the most frequent words of the human reference per passage, z-scored against human "
                   "passages of the same length; Delta = mean absolute z")
    NEEDS = {"human"}
    fire_z = 1.5

    def build(self, docs, outdir, mfw=150, **kw):
        hum = [d["text"] for d in docs if d["side"] == "human"]
        c = Counter()
        for t in hum: c.update(words(t))
        fw = function_words()
        top = [w for w, _ in c.most_common() if w in fw][:mfw]   # function words only: topic words are not style
        def fn(ch):
            ws = words(ch); n = max(1, len(ws)); cc = Counter(ws)
            return {w: 100 * cc[w] / n for w in top}
        st, n = chunk_stats(hum, fn)
        deltas = []
        for t in hum[:400]:
            for ch in chunks(t)[:5]: deltas.append(self._delta(fn(ch), st, top)[0])
        data = {"words": top, "stats": st, "delta_mean": float(np.mean(deltas)), "delta_sd": float(np.std(deltas, ddof=1))}
        return self.write(outdir, data, {"human_docs": len(hum), "human_chunks": n, "mfw": mfw})

    @staticmethod
    def _delta(rates, st, top):
        zs = {w: (rates[w] - st[w]["mean"]) / max(st[w]["sd"], 0.05) for w in top}
        return float(np.mean([abs(capped(z)) for z in zs.values()])), zs

    def score(self, text, ctx):
        top, st = self.data["words"], self.data["stats"]
        ws = words(text); n = max(1, len(ws)); cc = Counter(ws)
        d, zs = self._delta({w: 100 * cc[w] / n for w in top}, st, top)
        cw = ctx.setdefault("_cw", contract_words())
        F = [{"key": w, "z": z, "direction": "too_high" if z > 0 else "too_low", "value": cc[w],
              "human": st[w]["mean"] * n / 100} for w, z in zs.items() if not touches_contract(w, cw)]
        return {"distance": max(0.0, (d - self.data["delta_mean"]) / max(self.data["delta_sd"], 1e-6)), "delta": d, "findings": F}

    def target_for(self, f, text, ctx):
        # a single extra use of a word human passages rarely use is not a style habit: target only a difference of
        # at least 2 uses, or a word human passages of this length use about 1.5 times or more and this one never uses
        if not (abs(f["value"] - f["human"]) >= 2 or (f["value"] == 0 and f["human"] >= 1.5)): return None
        more = f["direction"] == "too_low"
        return {"artifact": self.name, "key": f["key"], "direction": f["direction"], "priority": min(abs(f["z"]), 5),
                "text": "the word \"%s\": human passages of this length use it about %.1f times, this one %d times; %s" % (
                    f["key"], f["human"], f["value"], "where it fits, use it (for example by writing the plain construction it "
                    "belongs to)" if more else "use it less (restructure the sentences that repeat it)"), "before": None, "after": []}


# ---------------------------------------------------------------- punctuation and sentence length
PUNCT = {
    "semicolons_per_100w": lambda t: len([m for m in re.finditer(";", t) if not _cite_semi(t, m.start())]),
    "colons_per_100w": lambda t: len(re.findall(r":(?!//)", t)),
    "em_dashes_per_100w": lambda t: t.count("\u2014"),
    "parentheses_per_100w": lambda t: t.count("("),
    "commas_per_100w": lambda t: t.count(","),
    "comma_then_ing_per_100w": lambda t: len(re.findall(r",\s+[a-z]+ing\b", t)),
}
NICE = {"semicolons_per_100w": "semicolons", "colons_per_100w": "colons", "em_dashes_per_100w": "em dashes",
        "parentheses_per_100w": "parentheses", "commas_per_100w": "commas",
        "comma_then_ing_per_100w": "a comma followed by an -ing word (\", enabling ...\")",
        "sentence_length_mean": "mean sentence length in words", "sentence_length_sd": "spread (SD) of sentence lengths in words"}


def _cite_semi(t, i):
    left = t[:i]
    return left.count("(") > left.count(")") or bool(re.search(r"(et al\.|\(\d{4}[a-z]?\)|\b\d{4}[a-z]?\)?)\s*$", left)
                                                     and re.match(r"^\s*[A-Z][\w'\-]+( et al\.| &| and|\s*\(|,? \d{4})", t[i + 1:]))


def _punct_profile(t):
    w = max(1, len(words(t))); L = [len(words(s)) for s in sentences(t)] or [0]
    out = {k: 100 * f(t) / w for k, f in PUNCT.items()}
    out["sentence_length_mean"] = float(np.mean(L)); out["sentence_length_sd"] = float(np.std(L)) if len(L) > 1 else 0.0
    return out


@register
class Punctuation(Artifact):
    name = "punctuation"
    library = "counting; Czuma (2026) em-dash rates; Munoz-Ortiz et al. (2024) sentence-length spread"
    description = "punctuation rates and the mean and spread of sentence length, against human passages of the same length"
    NEEDS = {"human"}
    fire_z = 1.0

    def build(self, docs, outdir, **kw):
        hum = [d["text"] for d in docs if d["side"] == "human"]
        st, n = chunk_stats(hum, _punct_profile)
        return self.write(outdir, {"stats": st}, {"human_docs": len(hum), "human_chunks": n})

    def score(self, text, ctx):
        p = _punct_profile(text); st = self.data["stats"]
        F = [{"key": k, "z": (v - st[k]["mean"]) / max(st[k]["sd"], 1e-6), "value": v, "human": st[k]["mean"]} for k, v in p.items()]
        for f in F: f["direction"] = "too_high" if f["z"] > 0 else "too_low"
        return {"distance": float(np.mean([max(0.0, abs(capped(f["z"])) - 1) for f in F])), "findings": F}

    def target_for(self, f, text, ctx):
        unit = "" if f["key"].startswith("sentence") else " per 100 words"
        return {"artifact": self.name, "key": f["key"], "direction": f["direction"], "priority": min(abs(f["z"]), 5),
                "text": "%s: %.1f%s here, about %.1f in human passages of this length (%+.1f SD); %s" % (
                    NICE[f["key"]], f["value"], unit, f["human"], f["z"],
                    "reduce it by rewording, not by swapping one mark for another" if f["direction"] == "too_high" else
                    ("vary sentence length: let a short plain sentence stand next to a long one" if "sd" in f["key"] else "raise it where natural")),
                "before": None, "after": []}


# ---------------------------------------------------------------- sentence openers by kind
CONNECTIVES = set("however moreover furthermore additionally thus therefore hence consequently specifically notably "
                  "importantly crucially indeed similarly likewise conversely nevertheless nonetheless instead finally "
                  "overall together".split())
SUBORD = set("when while because although though if since unless whereas as once after before".split())
PREP = set("in on for with by from at to under across within through over beyond among between during against "
           "without into via".split())


def opener_kind(s):
    ws = re.findall(r"[A-Za-z]+", s)
    if not ws: return "other"
    w = ws[0].lower()
    if w in CONNECTIVES: return "connective"
    if w in ("this", "these", "such"): return "this_these"
    if w in ("we", "our", "us"): return "we_our"
    if w in ("the", "a", "an"): return "article"
    if w in ("it", "they", "its", "their"): return "pronoun"
    if w in PREP: return "preposition"
    if w in SUBORD: return "subordinator"
    if w.endswith("ing"): return "ing_form"
    if w.endswith("ly"): return "ly_adverb"
    if w in ("there", "here"): return "there_here"
    if ws[0][0].isupper() and len(ws[0]) > 1 and (ws[0].isupper() or any(c.isupper() for c in ws[0][1:])): return "name_or_acronym"
    return "other"


KINDS = ["connective", "this_these", "we_our", "article", "pronoun", "preposition", "subordinator", "ing_form",
         "ly_adverb", "there_here", "name_or_acronym", "other"]


def _open_profile(t):
    S = sentences(t); n = max(1, len(S)); c = Counter(opener_kind(s) for s in S)
    return {k: c[k] / n for k in KINDS}


@register
class Openers(Artifact):
    name = "openers"
    library = "counting; sentence-opening kinds (first word), against human passages of the same length"
    description = "share of sentences that open with a connective, this/these, we/our, an article, a preposition, ..."
    NEEDS = {"human"}
    fire_z = 1.0

    def build(self, docs, outdir, **kw):
        hum = [d["text"] for d in docs if d["side"] == "human"]
        st, n = chunk_stats(hum, _open_profile)
        return self.write(outdir, {"stats": st}, {"human_docs": len(hum), "human_chunks": n})

    def score(self, text, ctx):
        p = _open_profile(text); st = self.data["stats"]; ns = max(1, len(sentences(text)))
        F = []
        for k, v in p.items():
            z = (v - st[k]["mean"]) / max(st[k]["sd"], 0.03)
            F.append({"key": k, "z": z, "direction": "too_high" if z > 0 else "too_low", "value": round(v * ns), "human": st[k]["mean"] * ns})
        return {"distance": float(np.mean([max(0.0, abs(capped(f["z"])) - 1) for f in F])), "findings": F}

    TARGET_KINDS = {"connective", "this_these", "we_our", "pronoun", "preposition", "subordinator", "ing_form",
                    "ly_adverb", "there_here"}   # article, name_or_acronym and other are measured, not targeted

    def target_for(self, f, text, ctx):
        if f["key"] not in self.TARGET_KINDS: return None
        ex = [s[:80] for s in sentences(text) if opener_kind(s) == f["key"]][:2]
        nice = f["key"].replace("_", " ")
        return {"artifact": self.name, "key": f["key"], "direction": f["direction"], "priority": min(abs(f["z"]), 5),
                "text": "sentences opening with %s: %d here, about %.1f in human passages of this length; %s" % (
                    nice, f["value"], f["human"], "open some of them differently" if f["direction"] == "too_high"
                    else "where natural, open a sentence this way"),
                "before": " | ".join(ex) or None, "after": []}
