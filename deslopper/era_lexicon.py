#!/usr/bin/env python3
"""Era lexicon: words, phrases, sentence openers and punctuation whose use in academic papers changed after chat
language models arrived, and the pre-2023 human alternatives.

Data (`data/era_lexicon/era_terms.json`) comes from whole-paper prose of 1,761 arXiv papers in six fields (cs.CL, cs.LG,
cs.CV, stat.ME, astro-ph.CO, q-bio.NC), first posted August to November of 2018, 2022 and 2026, about 100 papers per
field and year. A term ROSE when its 2026-vs-2022 change exceeds its 2018-vs-2022 change (ordinary drift before chat
models), with a paper-level bootstrap interval above zero, in at least 5 of the 6 fields, by two measures (counts,
Monroe et al. 2008 log-odds with an informative Dirichlet prior; and the share of papers using it). Each term also
carries a third, separate check: held-out technical paper submissions against 150 human 2018/2022 arXiv papers.

What it is for:
  * `era_hits(text)`: risen terms in a passage, each with how far its rate in the passage is above the pre-2023 human
    rate, in human standard deviations (an overdispersed count score, so one use in a short passage counts but does
    not dominate), and its pre-2023 alternatives;
  * `era_load(text)`: risen-term and fallen-term uses per 100 words (a passage-level measure);
  * `code_edits(text, protected)`: the edits that need no language model (see CODE_EDITS below).
No model is trained; everything is counting.
"""
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "era_lexicon", "era_terms.json")
_T = None
# terms that rose because the subject changed or because arXiv added disclosure statements, not because writing changed
TOPIC_OR_DISCLOSURE = re.compile(r"\b(llms?|ai|gpt|claude|gemini|chatgpt|agents?|agentic|foundation models?|large language models?|"
                                 r"generative ai|responsibility|tools?|prompts?|prompting|benchmark|benchmarks|instruction)\b")


def load():
    global _T
    if _T is None:
        d = json.load(open(DATA, encoding="utf-8"))
        _T = {"meta": {k: v for k, v in d.items() if k != "terms"}, "terms": d["terms"]}
        _T["rose"] = [t for t in d["terms"] if t["status"] == "rose" and t["type"] in ("w", "b", "t", "o1", "o2", "pu")
                      and not t["topic_guard_noun"] and not TOPIC_OR_DISCLOSURE.search(t["term"])]
        # punctuation habits used by nearly every paper in every year cannot pass the presence test (the share of
        # papers using them is already about 1); they count as risen on the count test alone (interval above zero, at
        # least 5 of 6 fields). This admits "comma followed by an -ing word" (2,276 to 4,205 per million words).
        _T["rose"] += [t for t in d.get("near_universal_punctuation", [])]
        _T["fell"] = [t for t in d["terms"] if t["status"] == "fell" and t["type"] in ("w", "b", "t", "o1", "o2", "pu")
                      and not t["topic_guard_noun"]]
    return _T


TOKEN = re.compile(r"[A-Za-z]+|[;:,()\u2014\u2013\"\u201c?!]|\S")
PUNCT = {"semicolon": ";", "colon": ":", "em_dash": "\u2014", "en_dash": "\u2013", "comma": ","}


def _tokens(text):
    return [t.lower() for t in TOKEN.findall(text)]


def _sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(\[])", " ".join(text.split())) if s.strip()]


def _count(term, text):
    """Uses of a term in a passage: whole-token phrase match; openers only at sentence starts; punctuation marks."""
    t = term["term"]
    if term["type"] == "pu":
        if t == "comma_then_ing":
            return len(re.findall(r",\s+[a-z]+ing\b", text))
        if t == "semicolon":   # the arXiv extractor removed citations, so citation-list semicolons are not counted
            return sum(1 for m in re.finditer(";", text) if not _citation_semicolon(text, m.start()))
        ch = PUNCT.get(t)
        return text.count(ch) if ch else 0
    if term["type"] in ("o1", "o2"):
        n = 0
        for s in _sentences(text):
            toks = _tokens(s)
            q = t.split()
            if toks[:len(q)] == q: n += 1
        return n
    toks = _tokens(text); q = t.split(); L = len(q)
    alpha = [x for x in toks]
    return sum(1 for i in range(len(alpha) - L + 1) if alpha[i:i + L] == q)


def _denominator(term, text):
    if term["type"] in ("o1", "o2"): return max(1, len(_sentences(text)))
    return max(1, len(re.findall(r"[A-Za-z]+", text)))


def deviation(term, n, den):
    """How far n uses in den words (or sentences) are above the pre-2023 human rate, in human SD: (n - expected) over
    the square root of the Poisson variance plus the between-paper variance of the human rate."""
    mu, sd = term["pre2023_rate_mean"], term["pre2023_rate_sd"]
    exp = mu * den
    return (n - exp) / math.sqrt(max(1e-9, exp + (sd * den) ** 2))


_FUNC = set("""a an the of to in on at by for from with as and or but nor so yet if than that this these those it its
is are was were be been being has have had do does did not no we our us they their he she his her which who whom whose
what when where while how why can could may might must shall should will would there here""".split())


def _useful_alternative(term, alt):
    """An alternative shown to an editor: alphabetic words, at least 5 times more typical of this term's slots than of
    slots in general, and not a lone function word unless the term itself is one."""
    a = alt["alternative"]
    if a == "(delete)": return True
    if not re.fullmatch(r"[a-z]+(?: [a-z]+)*", a) or alt.get("lift", 0) < 5: return False
    return not (set(a.split()) <= _FUNC) or set(term.split()) <= _FUNC


def era_hits(text, protected=(), min_per_million=30.0, min_iclr_z=2.0):
    """Risen terms used in the passage that are common enough to be a recognisable habit (at least min_per_million
    per million words, or sentences for openers, in 2026 papers) and confirmed on the separate ICLR comparison
    (held-out technical papers vs human 2018/2022 papers, z at least min_iclr_z). Ranked by deviation =
    uses x natural log of (2026 rate + 1) / (mean 2018/2022 rate + 1). Terms the paper defines (protected) are skipped.
    deviation_sd is the passage's distance from the pre-2023 human rate in human standard deviations."""
    T = load(); prot = " ".join(p.lower() for p in protected)
    parts = {x for p in protected for x in re.split(r"[\s\-]+", p.lower()) if x}   # components of protected compounds
    out = []
    for t in T["rose"]:
        pm = t["per_million"]
        if pm[2] < min_per_million or t["iclr_flagged_vs_human_z"] < min_iclr_z: continue
        n = _count(t, text)
        if n and t["type"] in ("w", "b", "t"):   # uses inside a hyphenated compound ("matched-estimator") are terms
            n = len(re.findall(r"(?<![\w-])%s(?![\w-])" % re.escape(t["term"]).replace("\\ ", "\\s+"), text.lower()))
        if not n: continue
        if t["type"] in ("w", "b", "t") and re.search(r"(?<![\w-])%s(?![\w-])" % re.escape(t["term"]), prot): continue
        if t["type"] in ("w", "b", "t") and any(w in parts for w in t["term"].split() if w not in _FUNC): continue
        den = _denominator(t, text)
        lrr = math.log((pm[2] + 1) / ((pm[0] + pm[1]) / 2 + 1))
        out.append({"term": t["term"], "type": t["type"], "uses": n, "deviation": round(n * lrr, 3), "log_rate_ratio": round(lrr, 3),
                    "deviation_sd": round(deviation(t, n, den), 2), "per_million": pm,
                    "iclr_flagged_vs_human_z": t["iclr_flagged_vs_human_z"],
                    "alternatives": [a for a in t["alternatives"] if _useful_alternative(t["term"], a)][:4]})
    out.sort(key=lambda h: -h["deviation"])
    kept = []   # one hit per habit: drop a term whose words overlap a higher-ranked kept term ("ask" under "we ask")
    for h in out:
        q = set(h["term"].split())
        if any(q & set(k["term"].split()) - _FUNC or q == set(k["term"].split()) for k in kept): continue
        kept.append(h)
    return kept


def era_load(text):
    """Uses per 100 words of risen terms (words, phrases, openers, punctuation; topic and disclosure terms excluded;
    the same filters as era_hits: at least 30 per million in 2026 and ICLR-confirmed) and of fallen terms (at least 30
    per million in 2018 or 2022). Overlapping phrases each count, so this is a load score, not a token share."""
    T = load(); w = max(1, len(re.findall(r"[A-Za-z]+", text)))
    up = sum(_count(t, text) for t in T["rose"] if t["per_million"][2] >= 30 and t["iclr_flagged_vs_human_z"] >= 2)
    down = sum(_count(t, text) for t in T["fell"] if max(t["per_million"][:2]) >= 30)
    return {"rose_per_100w": round(100 * up / w, 2), "fell_per_100w": round(100 * down / w, 2), "words": w}


# ---------------------------------------------------------------- edits that need no language model

def _cap(s):
    return s[:1].upper() + s[1:] if s else s


def _finite(tok):
    return tok.tag_ in ("VBZ", "VBP", "VBD", "MD") or any(
        c.dep_ in ("aux", "auxpass") and c.tag_ in ("VBZ", "VBP", "VBD", "MD") for c in tok.children)


def _independent_clause(s, nlp):
    """True when the span has a subject whose head is a finite verb (spaCy dependency parse)."""
    return any(t.dep_ in ("nsubj", "nsubjpass", "csubj", "expl") and _finite(t.head) for t in nlp(s))


CITE_LEFT = re.compile(r"(et al\.|\(\d{4}[a-z]?\)|\b\d{4}[a-z]?\)?)\s*$")
CITE_RIGHT = re.compile(r"^\s*[A-Z][\w\u00C0-\u024F'\-]+( et al\.| &| and|\s*\(|,? \d{4})")


def _citation_semicolon(text, i):
    """True when the semicolon at index i separates two citations (a citation ends right before it and an author name
    starts right after it), or sits inside parentheses."""
    left = text[:i]
    return left.count("(") > left.count(")") or bool(CITE_LEFT.search(left) and CITE_RIGHT.match(text[i + 1:]))


ABBREV = ("et al.", "e.g.", "i.e.", "cf.", "Fig.", "Eq.", "Sec.", "App.", "vs.", "etc.")
_END = re.compile(r"[.!?][\"')\]]*\s+(?=[A-Z(\[])")


def _ends(text):
    """Sentence-end positions, skipping a full stop that ends an abbreviation such as "et al."."""
    return [m.end() for m in _END.finditer(text) if not text[:m.start() + 1].endswith(ABBREV)]


def _last_sentence(text):
    e = _ends(text)
    return text[e[-1]:] if e else text


def _first_sentence(text):
    e = _ends(text)
    return text[:e[0]] if e else text


def code_edits(text, protected=(), nlp=None):
    """Deterministic, meaning-preserving edits toward pre-2023 usage. Returns (new_text, list of edits).

    1. Sentence-initial "We therefore <verb>" / "It therefore <verb>" -> "Therefore, we <verb>" (sentence-initial
       "therefore ," fell from 7,829 to 2,366 per million sentences, 2022 to 2026, while "we therefore" rose from 402 to
       3,231). Same words, same relation.
    2. Sentence-initial summary openers that rose and carry no relation word ("Together, ", "Taken together, ") are
       deleted when the rest of the sentence still starts with a subject.
    3. A semicolon between two independent clauses becomes a full stop (semicolons rose from 1,500 to 2,920 per million
       words, 2022 to 2026, in all six fields). Citation lists, and semicolons inside parentheses, are left alone.
    4. "rather than" before a noun phrase or an -ing form becomes "instead of" (the pre-2023 alternative in the same
       slot; "rather than" rose from 169 to 1,154 per million, "instead of" fell). Before a bare verb, an adjective,
       or after a comparative it is left alone.
    5. "Table N reports" / "Figure N reports" becomes "... shows" ("reports" rose from 48 to 257 per million words;
       "shows" is its most frequent pre-2023 alternative in the same slot).
    6. "substantially" before a comparative adjective or adverb becomes "much" ("substantially" rose from 60 to 277
       per million; "much" is its first non-empty pre-2023 alternative).
    Protected terms are never touched; no number, name, citation, negation or modal is added or removed.
    """
    edits = []
    if nlp is None:
        import spacy
        nlp = spacy.load("en_core_web_sm")
    sents = _sentences(text)
    out = []
    for s in sents:
        orig = s
        m = re.match(r"^(We|It)\s+therefore\s+(?=[a-z])", s)
        if m:
            s = "Therefore, %s %s" % (m.group(1).lower(), s[m.end():]); edits.append(("we_therefore_to_therefore_we", orig, s))
        m = re.match(r"^(Together|Taken together),\s+(?=(these|this|the|our|we|they|both|such)\b)", s)
        if m:
            s2 = _cap(s[m.end():]); edits.append(("delete_summary_opener", s, s2)); s = s2
        out.append(s)
    text2 = " ".join(out)
    # semicolons
    pieces = re.split(r"(;)", text2)
    res = pieces[0]
    for k in range(1, len(pieces), 2):
        left, right = res, pieces[k + 1]
        if _citation_semicolon(left + ";" + right, len(left)):
            res = left + ";" + right; continue
        lclause = _last_sentence(left)
        rclause = _first_sentence(right.strip())
        if len(lclause.split()) >= 4 and len(rclause.split()) >= 4 and _independent_clause(lclause, nlp) and _independent_clause(rclause, nlp):
            new = left.rstrip() + ". " + _cap(right.lstrip())
            edits.append(("semicolon_to_full_stop", lclause + ";" + rclause[:60], None)); res = new
        else:
            res = left + ";" + right
    text3 = res
    # rather than -> instead of
    doc = nlp(text3); toks = list(doc); repl = []
    for i in range(len(toks) - 2):
        t, u, nxt = toks[i], toks[i + 1], toks[i + 2]
        if t.lower_ != "rather" or u.lower_ != "than": continue
        if i > 0 and toks[i - 1].tag_ in ("JJR", "RBR"): continue          # "more X rather than Y"
        if nxt.tag_ not in ("DT", "NN", "NNS", "NNP", "NNPS", "PRP$", "VBG", "CD", "JJ", "VBN"): continue
        if nxt.tag_ in ("JJ", "VBN") and not (i + 3 < len(toks) and toks[i + 3].tag_.startswith("NN")): continue
        repl.append((t.idx, u.idx + len(u.text), "Instead of" if t.text == "Rather" else "instead of"))
    for a, b, r in sorted(repl, reverse=True):
        edits.append(("rather_than_to_instead_of", text3[max(0, a - 40):b + 40], None))
        text3 = text3[:a] + r + text3[b:]
    # Table/Figure N reports -> shows
    def _rep(m):
        edits.append(("reports_to_shows", m.group(0), None)); return m.group(1) + "shows"
    text3 = re.sub(r"\b((?:Table|Tables|Figure|Fig\.|Figures)\s+[A-Z]?\d+[a-z]?(?:\.\d+)?\s+)reports\b", _rep, text3)
    # substantially + comparative -> much
    doc = nlp(text3); toks = list(doc); repl = []
    for i in range(len(toks) - 1):
        if toks[i].lower_ == "substantially" and toks[i + 1].tag_ in ("JJR", "RBR"):
            repl.append((toks[i].idx, toks[i].idx + len(toks[i].text), "Much" if toks[i].text[0].isupper() else "much"))
    for a, b, r in sorted(repl, reverse=True):
        edits.append(("substantially_to_much", text3[max(0, a - 30):b + 30], None)); text3 = text3[:a] + r + text3[b:]
    return text3, edits
