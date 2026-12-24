"""Classical artifacts as plugins.

An *artifact* is something built from a corpus by counting, with no model training: a word list, a keyness table, a
function-word profile, a punctuation profile and so on. Each artifact is one plugin that does three things:

  build(corpus, outdir)   build the artifact from a corpus (human reference texts, optionally contrast texts that
                          are known or suspected model-written, optionally older human texts for a drift baseline)
                          and write it to outdir/<name>.json;
  score(text, ctx)        measure a passage against the artifact: a passage-level distance from the human reference
                          (0 = at the human level) and a list of findings, each with a direction (too high / too low);
  targets(text, ctx)      turn the largest findings into edit targets for an editor, each with a concrete
                          instruction and, where the artifact has them, examples (a BEFORE sentence in the habit and
                          AFTER sentences from the human reference).
A plugin also says whether a target was met after an edit (met), so the framework can report, per artifact, whether
it fired (had a finding beyond its threshold), was targeted (a target reached the editor) and moved (the passage
distance fell after the edit).

Corpus format (JSONL), one document per line: {"doc_id": ..., "text": ..., "side": "human" | "contrast",
"era": optional label such as "2018" / "2022" / "2026", "field": optional label}. Only "text" and "side" are
required. A plugin declares which sides it needs (NEEDS); the rebuild command skips a plugin whose needs the corpus
does not meet and says so.

Adding an artifact: copy plugins/_template.py, implement the three methods, and register it with @register. The
test tests/test_artifact_plugins.py runs the same checks on every registered plugin. Third-party plugins load from
the module names in the environment variable DESLOP_PLUGINS (comma separated).
"""
import importlib
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLED = os.path.join(os.path.dirname(HERE), "data", "artifacts")
REGISTRY = {}

TOKEN = re.compile(r"[A-Za-z]+(?:'[a-z]+)?|[;:,()\u2014\u2013?!.]")
WORD = re.compile(r"[A-Za-z]+(?:'[a-z]+)?")
ABBREV = ("et al.", "e.g.", "i.e.", "cf.", "Fig.", "Eq.", "Sec.", "App.", "vs.", "etc.")


def register(cls):
    REGISTRY[cls.name] = cls
    return cls


def sentences(text):
    out = []
    for s in re.split(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z(\[])", " ".join(text.split())):
        if out and out[-1].endswith(ABBREV): out[-1] += " " + s
        elif s.strip(): out.append(s)
    return out


def words(text):
    return [w.lower() for w in WORD.findall(text)]


def chunks(text, size=120):
    """Consecutive pieces of about `size` words at sentence boundaries: the passage scale at which profiles are
    estimated, so a z-score of a 100-word passage is compared with human passages of the same length."""
    out, cur, n = [], [], 0
    for s in sentences(text):
        cur.append(s); n += len(s.split())
        if n >= size: out.append(" ".join(cur)); cur, n = [], 0
    if n >= size // 2: out.append(" ".join(cur))
    return out


CITE_PAREN = re.compile(r"\((?:[^()]*?\b(?:19|20)\d\d[a-z]?\b[^()]*?)\)")
CITE_NARR = re.compile(r"\b[A-Z][\w\u00C0-\u024F'\-]+(?: (?:et al\.|and|&) ?[A-Z]?[\w\u00C0-\u024F'\-]*)? \((?:19|20)\d\d[a-z]?\)(?:\s*;\s*)?")
CITE_BRACK = re.compile(r"\[\d+(?:[,\u2013\-]\s*\d+)*\]")


def strip_citations(text):
    """Remove citations before counting: "(Li et al., 2021; Kovachki et al., 2023)", "Li et al. (2021);", "[12, 14]".
    The arXiv reference texts were extracted from LaTeX with citations removed; PDF text keeps them. Without this step
    "et al", proper-noun tag sequences and name openers measure the extractor, not the writing."""
    t = CITE_PAREN.sub("", text); t = CITE_NARR.sub("", t); t = CITE_BRACK.sub("", t)
    t = re.sub(r"\s+([,.;:])", r"\1", t); t = re.sub(r"[;,]\s*([.;])", r"\1", t)
    return " ".join(t.split()) if "\n" not in text else "\n\n".join(" ".join(x.split()) for x in t.split("\n\n"))


def read_corpus(path):
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip(): continue
            r = json.loads(line)
            if "text" not in r or r.get("side") not in ("human", "contrast"):
                raise ValueError("corpus line %d needs 'text' and 'side' (human or contrast)" % n)
            r["text"] = strip_citations(r["text"])
            yield r


def zscore(v, mean, sd, floor=1e-9):
    return (v - mean) / max(sd, floor)


def capped(x, c=3.0):
    return max(-c, min(c, x))


class Artifact:
    """Base class. Subclasses set name, family, description, NEEDS, and implement build/score/targets."""
    name = "base"
    family = "classical artifacts"
    library = "standard library"
    description = ""
    NEEDS = {"human"}
    fire_z = 1.0          # a finding fires when its |z| (or deviation) is at least this

    def __init__(self, data=None):
        self.data = data

    # ---- building and loading
    def build(self, docs, outdir, **kw):
        raise NotImplementedError

    def write(self, outdir, data, meta):
        os.makedirs(outdir, exist_ok=True)
        p = os.path.join(outdir, self.name + ".json")
        with open(p, "x", encoding="utf-8") as f:
            json.dump({"artifact": self.name, "meta": meta, "data": data}, f, ensure_ascii=False)
        self.data = data
        return p

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        a = cls(d["data"]); a.meta = d.get("meta", {})
        return a

    # ---- using
    def score(self, text, ctx):
        """Return {"distance": float >= 0, "findings": [{"key", "z", "direction", "value", "human", ...}]}."""
        raise NotImplementedError

    def targets(self, text, ctx, k=2):
        sc = self.score(text, ctx)
        out = []
        for f in sorted(sc["findings"], key=lambda f: -abs(f["z"])):
            if abs(f["z"]) < self.fire_z: break
            t = self.target_for(f, text, ctx)
            if t: out.append(t)
            if len(out) >= k: break
        return out

    def target_for(self, finding, text, ctx):
        return {"artifact": self.name, "key": finding["key"], "direction": finding["direction"],
                "priority": abs(finding["z"]), "text": finding.get("instruction") or "%s: %s (%.1f SD from the human reference)" % (
                    finding["key"], finding["direction"].replace("_", " "), finding["z"])}

    def met(self, target, old_text, new_text, ctx):
        """Default: the finding for this key moved toward the human level (|z| fell) or disappeared."""
        def z(t):
            for f in self.score(t, ctx)["findings"]:
                if f["key"] == target["key"]: return f["z"]
            return 0.0
        return abs(z(new_text)) < abs(z(old_text))

    def capability_row(self):
        return {"name": "artifact." + self.name, "family": self.family, "library": self.library,
                "definition": self.description, "coverage": "implemented",
                "where": "deslopper/artifacts/plugins (%s); deslop rebuild, deslop detect-rewrite" % self.name}


def load_plugins():
    from . import plugins  # noqa: F401  (each module registers itself)
    for mod in filter(None, os.environ.get("DESLOP_PLUGINS", "").split(",")):
        importlib.import_module(mod.strip())
    return REGISTRY


def load_artifacts(directory=None, names=None):
    """Load every registered artifact that has a built file in `directory` (default: the bundled artifacts)."""
    load_plugins()
    d = directory or BUNDLED
    out = {}
    for name, cls in REGISTRY.items():
        if names and name not in names: continue
        p = os.path.join(d, name + ".json")
        if os.path.exists(p): out[name] = cls.load(p)
        elif getattr(cls, "BUILD_FREE", False): out[name] = cls()
    return out
