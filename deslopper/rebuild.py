"""On-premise rebuild and detect-and-rewrite.

  deslop rebuild --corpus CORPUS.jsonl --out DIR [--only a,b] [--eras OLD,MID,NEW] [--fields F1,F2] [--n-process N]
      Build every registered artifact your corpus supports from your own texts, with no model training. CORPUS.jsonl
      has one document per line: {"text": ..., "side": "human" | "contrast", "era": optional, "field": optional}.
      "human" texts are your reference for how the writing should read (for example your own or your group's papers
      from before 2023). "contrast" texts are optional: texts you know or suspect were model-written. --eras makes the
      era lexicon compare human texts of the NEW period with MID, using MID versus OLD as the drift baseline. A plugin
      whose needs the corpus does not meet is skipped and listed in DIR/REBUILD_SUMMARY.json. Never overwrites.

  deslop detect-rewrite FILE --artifacts DIR --out OUT.json [--approach code|code_llm|best_of_n] [--n 4]
                        [--model ID] [--region R] [--profile P] [--targets 8]
      Split FILE into paragraphs, detect with every artifact in DIR (plus the build-free suite artifacts), apply the
      code edits, rewrite each paragraph with at most --targets targets (whole document in a cached prefix), check
      content, and write the edited text, every target, every candidate and the per-artifact coverage to OUT.json.
      --approach code needs no model.
"""
import argparse
import json
import os
import re
import sys
import threading
import time


def rebuild(argv):
    ap = argparse.ArgumentParser(prog="deslop rebuild")
    ap.add_argument("--corpus", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--only"); ap.add_argument("--eras"); ap.add_argument("--n-process", type=int, default=1)
    ap.add_argument("--engine-max-chunks", type=int, default=600)
    ap.add_argument("--fields", help="comma-separated field labels: keep only human documents of these fields "
                    "(a same-field reference; contrast documents are always kept)")
    a = ap.parse_args(argv)
    from .artifacts import load_plugins, read_corpus
    if os.path.exists(a.out) and os.listdir(a.out):
        print("deslop rebuild: %s exists and is not empty; choose a new directory (never overwrites)" % a.out); return 2
    os.makedirs(a.out, exist_ok=True)
    docs = list(read_corpus(a.corpus))
    if a.fields:
        keep = set(a.fields.split(","))
        docs = [d for d in docs if d["side"] == "contrast" or (d.get("field") in keep)]
    sides = {d["side"] for d in docs}
    eras = tuple(a.eras.split(",")) if a.eras else None
    summary = {"corpus": os.path.abspath(a.corpus), "fields": a.fields, "documents": len(docs),
               "human_documents": sum(d["side"] == "human" for d in docs), "contrast_documents": sum(d["side"] == "contrast" for d in docs), "sides": sorted(sides), "eras": eras,
               "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "built": {}, "skipped": {}}
    for name, cls in load_plugins().items():
        if a.only and name not in a.only.split(","): continue
        if getattr(cls, "BUILD_FREE", False):
            summary["skipped"][name] = "build-free: uses the suite's own analyses"; continue
        need = set(cls.NEEDS) - ({"contrast"} if eras else set())
        if not need <= sides:
            summary["skipped"][name] = "corpus lacks side(s) %s" % sorted(need - sides); continue
        t0 = time.time()
        try:
            p = cls().build(docs, a.out, eras=eras, n_process=a.n_process, max_chunks=a.engine_max_chunks)
            summary["built"][name] = {"file": p, "seconds": round(time.time() - t0, 1)}
        except Exception as e:  # noqa: BLE001 - report and continue with the other artifacts
            summary["skipped"][name] = "build failed: %s: %s" % (type(e).__name__, e)
        print(name, "built" if name in summary["built"] else summary["skipped"][name], flush=True)
    summary["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(os.path.join(a.out, "REBUILD_SUMMARY.json"), "x") as f: json.dump(summary, f, indent=1)
    return 0


def default_ctx(document, analyzer=None, nlp=None):
    """Context shared by all artifacts: spaCy sm for tagging, the suite analyzer for engine and rules, the document's
    protected technical vocabulary (words it uses 3 or more times that are not style words, plus its canonical terms)."""
    import spacy
    from . import native_rewrite as nr
    base = {"nlp": nlp or spacy.load("en_core_web_sm"), "nlp_lock": threading.Lock(), "analyzer": analyzer or nr.SuiteAnalyzer(),
            "analyzer_lock": threading.Lock(), "_analysis": {}}
    return for_document(base, document)


def for_document(base, document):
    """A copy of a context with the protection functions of another document (reuses the loaded models)."""
    from . import native_rewrite as nr
    from .artifacts.common import FUNC
    from .preservation_contract import load_rules
    pc = {}
    for w in re.findall(r"[a-z][a-z\-]+", document.lower()): pc[w] = pc.get(w, 0) + 1
    fw = set(load_rules()["rules"]["function_words"]) | nr._STOP | FUNC
    style = set("""rather under while across every within through over beyond among between toward towards against without
also only even still yet just then thus therefore hence however instead""".split())
    terms = nr.term_list(document)
    def protected(text):
        ws = {w for w in re.findall(r"[a-z][a-z\-]+", text.lower()) if w not in fw and w not in style and len(w) > 3
              and (pc.get(w, 0) >= 3 or ("-" in w and pc.get(w, 0) >= 2))}   # a hyphenated compound used twice is a term
        return ws | {t for t in terms if t.lower() in text.lower() and not all(x in style or x in fw for x in t.lower().split())}
    def paper_vocabulary(w):
        return all(x in fw or pc.get(x, 0) >= 3 for x in re.findall(r"[a-z][a-z\-]+", w.lower())) or w.lower() in (t.lower() for t in terms)
    return dict(base, protected_fn=protected, paper_vocabulary=paper_vocabulary, paper_counts=pc)


def detect_rewrite(argv):
    ap = argparse.ArgumentParser(prog="deslop detect-rewrite")
    ap.add_argument("file"); ap.add_argument("--artifacts"); ap.add_argument("--out", required=True)
    ap.add_argument("--approach", default="best_of_n", choices=["code", "code_llm", "best_of_n"])
    ap.add_argument("--n", type=int, default=4); ap.add_argument("--targets", type=int, default=8)
    ap.add_argument("--model", default="us.anthropic.claude-opus-5-5"); ap.add_argument("--region"); ap.add_argument("--profile")
    a = ap.parse_args(argv)
    if os.path.exists(a.out): print("deslop detect-rewrite: %s exists (never overwrites)" % a.out); return 2
    from .artifacts import load_artifacts
    from . import artifact_rewrite as ar
    from . import native_rewrite as nr
    doc = open(a.file, encoding="utf-8").read()
    arts = load_artifacts(a.artifacts)
    ctx = default_ctx(doc)
    wp = os.path.join(a.artifacts or os.path.join(os.path.dirname(__file__), "data", "artifacts"), "selection_weights.json")
    if os.path.exists(wp):   # detector-free weights fitted with `deslop fit-weights`; otherwise the round-1 score
        from .artifacts import weights as W
        ctx["selection_weights"] = W.load(wp)
    provider = None
    if a.approach != "code":
        from .bedrock_provider import converse_cached
        provider = converse_cached(a.model, region=a.region, profile=a.profile)
    out_pars, logs = [], []
    for p in nr.paragraphs(doc):
        if len(p.split()) < 30: out_pars.append(p); continue
        ctx["protected"] = prot = ctx["protected_fn"](p)
        before = ar.score_all(p, arts, ctx)
        new, log = ar.rewrite_unit(p, p, doc, arts, ctx, provider, approach=a.approach, n=a.n, k=a.targets, protected=prot)
        after = ar.score_all(new, arts, ctx)
        log["coverage"] = ar.coverage(before, after, log["targets"], arts)
        log["words_changed"] = ar.changed(p, new)
        out_pars.append(new); logs.append(log)
    res = {"input": os.path.abspath(a.file), "approach": a.approach, "artifacts": sorted(arts), "text": "\n\n".join(out_pars),
           "paragraphs": logs, "cost_usd": round(provider.stats["usd"], 4) if provider else 0.0}
    with open(a.out, "x", encoding="utf-8") as f: json.dump(res, f, ensure_ascii=False, indent=1)
    print(a.out); return 0


def fit_weights(argv):
    """deslop fit-weights --units UNITS.jsonl --artifacts DIR --out DIR/selection_weights.json
    UNITS.jsonl: held-out passages {"text", "side": human|contrast, "doc_id"} that were NOT used to build the artifacts.
    Writes per-artifact AUC (paper-level bootstrap), weights and a 2-fold check. No detector is involved."""
    ap = argparse.ArgumentParser(prog="deslop fit-weights")
    ap.add_argument("--units", required=True); ap.add_argument("--artifacts"); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out): print("deslop fit-weights: %s exists (never overwrites)" % a.out); return 2
    from .artifacts import load_artifacts, weights as W
    from . import artifact_rewrite as ar
    arts = load_artifacts(a.artifacts); base = default_ctx("x"); rows = []
    for l in open(a.units, encoding="utf-8"):
        if not l.strip(): continue
        u = json.loads(l); c = for_document(base, u["text"]); c["protected"] = c["protected_fn"](u["text"])
        sc = ar.score_all(u["text"], arts, c)
        rows.append({"paper": u.get("doc_id", u["text"][:40]), "side": u["side"], "dist": {k: v["distance"] for k, v in sc.items()}})
    names = sorted(rows[0]["dist"]); w = W.fit(rows, names)
    W.save(a.out, w, {"units": len(rows), "cross_check": W.cross_check(rows, names)})
    print(a.out); return 0
