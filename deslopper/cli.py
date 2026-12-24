"""deslop: one command line for the consolidated deslopper.

Tiers (see README.md):
  standard library : prompt, vocab lookup/rare/build/lists, scan, preserve, report, recommend
  [vocab]          : vocab contrast with TF-IDF (scikit-learn); log-odds works without it
  [parser]         : check, features, extract of PDFs (spaCy en_core_web_trf and optional parsers);
                     structure uses spaCy when present and a simple path otherwise
  [meaning]        : --meaning on preserve/report (cached local NLI and embedding models)
  rewriting        : not in this command; use `deslop rewrite` (full mode)

Run `deslop COMMAND --help` for the options of each command. Exit codes: 0 success or accept,
1 reject (preservation veto), 2 usage or input error, 3 author review required.
"""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
WORD_LISTS = os.path.join(DATA, "word_lists")

USAGE = """usage: deslop COMMAND [options]

commands:
  prompt show                     print the standalone prompt (paste it into any chat model)
  prompt build --out FILE         rebuild the standalone prompt from the base prompt and rule files
  prompt contract [--out FILE | --check FILE]
                                  generate or verify the preservation-contract section
  vocab lookup WORD... [--family W]
                                  academic frequency and IDF for exact word forms
  vocab rare FILE [--max-academic-papers 1]
                                  words in a draft that are absent or rare in academic papers
  vocab build --academic JSONL --out-dir DIR
                                  build your own academic word table
  vocab contrast GROUPS.jsonl [--top-k 25] [--min-docs 2] [--min-count 2] [--out FILE]
                                  TF-IDF and log-odds terms per group, e.g. (model, domain, task)
  vocab lists [--word W]          list the bundled forensic word lists, or find W in them
  scan FILE [--section S] [--rare-words] [--json OUT]
                                  quick scan: response residue, typography, self-sabotage cues
  check FILE [--source ORIG] [--engine v7|v6|v3] [--json OUT] ...
                                  full document check with parser diagnostics
  features FILE [--engine v7|v6|v5|v3] --json OUT
                                  every document-level measurement from the feature engine
  structure FILE [--parser auto|spacy|simple] [--json OUT]
                                  proposition redundancy, relation graph, information density,
                                  and density-raising recommendations (diagnostic only)
  capabilities [--status S] [--family F]
                                  which linguistic capabilities are implemented or only registered
  recommend REPORT.json [--top 20] [--min-severity 1]
                                  ranked recommendations from a check, scan or structure report
  preserve ORIGINAL EDITED [--operation OP] [--deleted F] [--meaning]
                                  preservation check for one edit
  report EDITS.jsonl --out REPORT.md [--json OUT] [--meaning]
                                  preservation report over a batch of edits
  extract FILE --out TEXT         extract body prose from .tex, .md, .txt or .pdf
  rebuild --corpus CORPUS.jsonl --out DIR [--eras OLD,MID,NEW] [--only a,b]
                                  build every classical artifact from your own corpus (no training)
  fit-weights --units HELDOUT.jsonl --artifacts DIR --out DIR/selection_weights.json
                                  detector-free best-of-N weights from held-out human and contrast passages
  artifacts                       list the registered artifact plugins
"""


def _prompt(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print("usage: deslop prompt {show,build,contract} ...")
        return 0 if argv else 2
    sub, rest = argv[0], argv[1:]
    if sub == "show":
        with open(os.path.join(HERE, "prompt", "STANDALONE_PROMPT.md"), encoding="utf-8") as f:
            sys.stdout.write(f.read())
        return 0
    if sub == "build":
        from . import build_prompt_edition
        return build_prompt_edition.main(rest) or 0
    if sub == "contract":
        from . import build_rule_copies
        old = sys.argv
        sys.argv = ["deslop prompt contract"] + rest
        try:
            build_rule_copies.main()
        except SystemExit as e:
            return int(e.code or 0)
        finally:
            sys.argv = old
        return 0
    print("unknown prompt command: %s" % sub)
    return 2


def _contrast(argv):
    import argparse
    from . import corpus_contrast
    ap = argparse.ArgumentParser(prog="deslop vocab contrast",
                                 description="TF-IDF and informative-prior log-odds terms per group")
    ap.add_argument("groups", help="JSONL rows with 'group' (string or list) and 'text'")
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--min-docs", type=int, default=2)
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--out", help="write JSON here (refuses to overwrite); default prints it")
    a = ap.parse_args(argv)
    items = []
    with open(a.groups, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                g = r["group"]
                items.append((tuple(g) if isinstance(g, list) else (str(g),), r["text"]))
            except (json.JSONDecodeError, KeyError) as e:
                print("line %d: needs JSON with 'group' and 'text' (%s)" % (n, e))
                return 2
    res = corpus_contrast.contrast(items, top_k=a.top_k, min_docs=a.min_docs, min_count=a.min_count)
    ser = {" | ".join(k): v for k, v in sorted(res.items())}
    text = json.dumps(ser, indent=1, ensure_ascii=False)
    if a.out:
        with open(a.out, "x", encoding="utf-8") as f:
            f.write(text + "\n")
        print(a.out)
    else:
        print(text)
    return 0


def _lists(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="deslop vocab lists", description="Bundled forensic word lists")
    ap.add_argument("--word", help="find this exact word or phrase in the first column of every list")
    a = ap.parse_args(argv)
    paths = []
    for root, _d, files in os.walk(WORD_LISTS):
        for fn in sorted(files):
            if fn.endswith(".csv"):
                paths.append(os.path.join(root, fn))
    paths.sort()
    hits = 0
    for p in paths:
        rel = os.path.relpath(p, WORD_LISTS)
        with open(p, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        if not a.word:
            print("%6d rows  %s" % (max(len(rows) - 1, 0), rel))
            continue
        header = rows[0] if rows else []
        for r in rows[1:]:
            if r and r[0].strip().lower() == a.word.lower():
                hits += 1
                print("%s: %s" % (rel, json.dumps(dict(zip(header, r)), ensure_ascii=False)))
    if a.word and not hits:
        print("%r not found in %d lists" % (a.word, len(paths)))
    return 0


def _vocab(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print("usage: deslop vocab {lookup,rare,build,contrast,lists} ...")
        return 0 if argv else 2
    sub, rest = argv[0], argv[1:]
    if sub == "lookup":
        from . import academic_reference
        return academic_reference.main(rest) or 0
    if sub == "rare":
        if not rest or rest[0].startswith("-"):
            print("usage: deslop vocab rare FILE [--max-academic-papers N] [--limit N]")
            return 2
        from . import academic_reference
        return academic_reference.main(["--text", rest[0]] + rest[1:]) or 0
    if sub == "build":
        from . import build_reference
        return build_reference.main(rest) or 0
    if sub == "contrast":
        return _contrast(rest)
    if sub == "lists":
        return _lists(rest)
    print("unknown vocab command: %s" % sub)
    return 2


def _features(argv):
    import argparse
    from . import extract
    ap = argparse.ArgumentParser(prog="deslop features",
                                 description="Document-level measurements from the feature engine")
    ap.add_argument("path")
    ap.add_argument("--engine", choices=["v7", "v6", "v5", "v3"], default="v7")
    ap.add_argument("--json", required=True, metavar="OUT")
    ap.add_argument("--pdf-filter", choices=["draft", "corpus", "all"], default="draft")
    ap.add_argument("--no-coref", action="store_true")
    ap.add_argument("--no-stanza", action="store_true")
    ap.add_argument("--no-benepar", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="do not try the GPU")
    a = ap.parse_args(argv)
    if a.engine == "v7":
        from .features_v7 import EngineV7 as cls
    elif a.engine == "v6":
        from .features_v6 import EngineV6 as cls
    elif a.engine == "v5":
        from .features_v5 import EngineV5 as cls
    else:
        from .parser_features import Engine as cls
    eng = cls(use_gpu=not a.cpu, want_coref=not a.no_coref, want_stanza=not a.no_stanza,
              want_benepar=not a.no_benepar)
    text, _raw, kind, _s, _c = extract.load(a.path, pdf_filter_mode=a.pdf_filter)
    feats = eng.profile(text)
    keys = [k for k in feats if not k.startswith("_")]
    payload = {"source": os.path.basename(a.path), "kind": kind, "engine": a.engine,
               "backends": eng.status(), "n_keys": len(keys), "features": feats}
    with open(a.json, "x", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, default=str)
    print("%d measurements (%d null with a stated reason) written to %s"
          % (len(keys), sum(1 for k in keys if feats[k] is None), a.json))
    return 0


LEGACY_REWRITE_MESSAGE = ("python -m deslopper %s is not part of the public build. Use `deslop rewrite FILE "
                          "--provider PROVIDER ...`, the full-mode rewrite (see README.md).")


def _legacy_rewrite_removed(cmd):
    sys.stderr.write(LEGACY_REWRITE_MESSAGE % cmd + "\n")
    return 2


def _capabilities(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="deslop capabilities",
                                 description="Linguistic capability register: implemented, registered or not applicable")
    ap.add_argument("--status", choices=["implemented", "registered", "not_applicable"])
    ap.add_argument("--family", help="substring of the family name")
    ap.add_argument("--library", help="substring of the library or backend")
    a = ap.parse_args(argv)
    with open(os.path.join(DATA, "capability_register.json"), encoding="utf-8") as f:
        reg = json.load(f)
    rows = [r for r in reg["rows"] if (not a.status or r["coverage"] == a.status)
            and (not a.family or a.family.lower() in r["family"].lower())
            and (not a.library or a.library.lower() in r["library"].lower())]
    for r in rows:
        print("%-15s %-32s %-45s %s" % (r["coverage"], r["family"][:32], r["name"][:45], r["where"]))
    print("%d of %d rows" % (len(rows), len(reg["rows"])))
    return 0


def _input_error(exc):
    """One-line message for an input, output or backend problem (exit 2), without a traceback."""
    if isinstance(exc, FileNotFoundError):
        return "input file not found: %s" % (exc.filename or exc)
    if isinstance(exc, FileExistsError):
        return "output file already exists (deslop never overwrites): %s; choose a new path" % (exc.filename or exc)
    if isinstance(exc, IsADirectoryError):
        return "expected a file but got a directory: %s" % (exc.filename or exc)
    if isinstance(exc, PermissionError):
        return "permission denied: %s" % (exc.filename or exc)
    if isinstance(exc, RuntimeError) and "spaCy did not load" in str(exc):
        return ("this command needs the parser tier: spaCy with en_core_web_trf did not load. Install it "
                "(pip install \".[parser]\" and python -m spacy download en_core_web_trf) or use a "
                "standard-library command such as `deslop scan`")
    if isinstance(exc, UnicodeDecodeError):
        return "input is not UTF-8 text: %s" % exc
    return None


def main(argv=None):
    """Run one command. Input, output and missing-backend errors exit 2 with one line on stderr;
    set DESLOP_DEBUG=1 to see the traceback instead."""
    try:
        return _main(argv)
    except (OSError, RuntimeError, UnicodeDecodeError) as exc:
        msg = _input_error(exc)
        if msg is None or os.environ.get("DESLOP_DEBUG"):
            raise
        sys.stderr.write("deslop: error: %s\n" % msg)
        return 2


def _main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(USAGE + "\n" + __doc__.split("\n\n", 1)[1])
        return 0 if argv else 2
    cmd, rest = argv[0], argv[1:]
    if cmd == "prompt":
        return _prompt(rest)
    if cmd == "vocab":
        return _vocab(rest)
    if cmd == "scan":
        from . import quick_scan
        return quick_scan.main(rest) or 0
    if cmd == "check":
        from . import document_check
        return document_check.main(rest) or 0
    if cmd == "features":
        return _features(rest)
    if cmd == "structure":
        from . import paragraph_analysis
        return paragraph_analysis.main(rest)
    if cmd == "capabilities":
        return _capabilities(rest)
    if cmd == "recommend":
        from . import recommend
        return recommend.main(rest)
    if cmd in ("rewrite", "detect-rewrite"):
        return _legacy_rewrite_removed(cmd)
    if cmd == "preserve":
        from . import portable_preservation_check
        return portable_preservation_check.main(rest)
    if cmd == "report":
        from . import preservation_report
        return preservation_report.main(rest)
    if cmd == "rebuild":
        from . import rebuild
        return rebuild.rebuild(rest)
    if cmd == "fit-weights":
        from . import rebuild
        return rebuild.fit_weights(rest)
    if cmd == "artifacts":
        from .artifacts import load_plugins, BUNDLED
        for name, cls in sorted(load_plugins().items()):
            built = os.path.exists(os.path.join(BUNDLED, name + ".json"))
            print("%-22s needs %-20s %-9s %s" % (name, ",".join(sorted(cls.NEEDS)) or "-", "bundled" if built else
                  ("build-free" if getattr(cls, "BUILD_FREE", False) else "not built"), cls.description[:90]))
        return 0
    if cmd == "extract":
        from . import extract
        return extract._cli(rest) or 0
    print("unknown command: %s\n\n%s" % (cmd, USAGE))
    return 2


if __name__ == "__main__":
    sys.exit(main())
