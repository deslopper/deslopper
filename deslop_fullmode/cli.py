"""Command line interface for the standalone academic ML Deslopper."""
import argparse
from contextlib import contextmanager, redirect_stdout
import datetime
import hashlib
import importlib.util
import json
import os
import platform
import sys
import threading
import time
from pathlib import Path

from deslopper import paragraph_loop as _pl
from deslopper.artifacts import load_artifacts

from . import __version__, CORE_SOURCE
from .analysis import analyze_document, load_reference_register, make_analyzer
from .fullmode import (DEFAULT_BATCH_CHARS, FullModeIncomplete, N_VARIANTS, ORDERING,
                       ORDERING_EVIDENCE, rewrite_document)
from .providers import PROVIDERS, get_provider
from .setup_full import run_setup

SECTIONS = ["abstract", "introduction", "related_work", "method", "results",
            "discussion", "limitations", "conclusion", "unknown"]
REQUIRED_PROBES = ["numpy", "spacy", "spacy_transformers", "stanza", "benepar",
                   "fastcoref", "sklearn", "wordfreq", "textstat", "networkx",
                   "nltk", "pyphen", "torch", "transformers", "isanlp_rst", "isanlp"]
OPTIONAL_PROBES = REQUIRED_PROBES + ["boto3", "anthropic", "openai"]


def _now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_new(path, text):
    target = Path(path)
    if target.exists():
        raise SystemExit("refusing to overwrite existing file: %s" % target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def _section(value):
    return None if value == "unknown" else value


def _components(text):
    analyzer, failure = make_analyzer()
    reference, register = load_reference_register()
    artifacts = load_artifacts()
    kit = (analyzer, reference, register, artifacts, _pl.paper_vocabulary(text))
    return kit, failure


def _analysis(text, input_path, section):
    kit, failure = _components(text)
    analyzer, reference, register, artifacts, _paper_terms = kit
    result = analyze_document(
        text, paper_id=Path(input_path).stem, analyzer=analyzer, artifacts=artifacts,
        reference=reference, register=register, section=_section(section))
    if failure:
        result["execution_failures"].insert(0, failure)
    return result, kit


def cmd_analyze(args):
    text = Path(args.input).read_text(encoding="utf-8")
    result, _kit = _analysis(text, args.input, args.section)
    report = {
        "tool": "deslop", "version": __version__, "command": "analyze",
        "created_utc": _now(), "section": args.section,
        "n_paragraphs": len(result["paragraphs"]),
        "n_findings": len(result["findings"]),
        "execution_failures": result["execution_failures"],
        "per_paragraph": result["per_paragraph"],
        "document_analysis": result.get("document_analysis"),
        "artifacts_loaded": result["artifacts_loaded"],
        "register_size": result["register_size"], "findings": result["findings"],
    }
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    _write_new(args.report, rendered + "\n") if args.report else print(rendered)
    return 1 if result["execution_failures"] else 0


def cmd_rewrite(args):
    text = Path(args.input).read_text(encoding="utf-8")
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    analysis_path = work_dir / "analysis_checkpoint.json"
    source_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
    kit, setup_failure = _components(text)
    result = None
    if analysis_path.exists():
        saved = json.loads(analysis_path.read_text(encoding="utf-8"))
        if (saved.get("input_sha256") == source_sha256
                and saved.get("section") == args.section):
            result = saved["analysis"]
    if result is None:
        analyzer, reference, register, artifacts, _paper_terms = kit
        result = analyze_document(
            text, paper_id=Path(args.input).stem, analyzer=analyzer,
            artifacts=artifacts, reference=reference, register=register,
            section=_section(args.section))
        if setup_failure:
            result["execution_failures"].insert(0, setup_failure)
        checkpoint = {"input_sha256": source_sha256, "section": args.section,
                      "analysis": result}
        temporary = analysis_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(checkpoint, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, analysis_path)
    elif setup_failure:
        result = dict(result)
        result["execution_failures"] = [setup_failure] + list(result.get("execution_failures", []))
    def make_provider(name, model, fake_mode, max_tokens=None, temperature="default"):
        kwargs = ({"mode": fake_mode} if name == "fake" else
                  {"model": model, "region": args.region, "profile": args.profile,
                   "max_tokens": max_tokens or args.max_tokens,
                   "temperature": args.temperature if temperature == "default" else temperature})
        return get_provider(name, **kwargs)
    if not args.experimental_closure_loop:
        return _cmd_rewrite_coarse_to_fine(args, text, result, make_provider)
    provider = make_provider(args.provider, args.model, args.fake_mode)
    if args.provider == "fake":
        critic_one = critic_two = provider
    else:
        critic_name = args.critic_provider or args.provider
        second_name = args.second_critic_provider or critic_name
        critic_model = args.critic_model or os.environ.get("DESLOP_CRITIC_MODEL")
        second_model = args.second_critic_model or os.environ.get("DESLOP_SECOND_CRITIC_MODEL")
        if not critic_model or not second_model:
            raise SystemExit("live full mode requires --critic-model and --second-critic-model")
        if (critic_name, critic_model) == (second_name, second_model):
            raise SystemExit("the two independent review models must have distinct provider/model identities")
        critic_one = make_provider(critic_name, critic_model, args.fake_mode)
        critic_two = make_provider(second_name, second_model, args.fake_mode)
    review_providers = {
        "factual_review_1": critic_one, "closure_review_1": critic_one,
        "clarity": critic_one, "style": critic_one, "repair": critic_one,
        "comparative_review_1": critic_one,
        "applicability_review_1": critic_one,
        "factual_review_2": critic_two, "closure_review_2": critic_two,
        "comparative_review_2": critic_two,
        "applicability_review_2": critic_two,
    }
    try:
        final, paragraphs, calls = rewrite_document(
            text, result, provider, args.work_dir,
            reference_corpus=args.reference_corpus, n_variants=args.variants,
            mode=args.mode, analyzer_kit=kit, section=_section(args.section),
            max_batch_chars=args.max_batch_chars,
            planning_provider=critic_one, review_providers=review_providers)
        error = None
    except FullModeIncomplete as exc:
        final, paragraphs, calls = text, [], {}
        error = str(exc)
    summary = {
        "paragraphs": len(result["paragraphs"]),
        "rewritten": sum(p.get("final_source", "").startswith("variant_") for p in paragraphs),
        "source_fallback": sum(p.get("final_source") == "source_fallback" for p in paragraphs),
        "incomplete": sum(str(p.get("status", "")).startswith("incomplete") for p in paragraphs),
    }
    report = {
        "tool": "deslop", "version": __version__, "command": "rewrite",
        "mode": args.mode, "created_utc": _now(), "section": args.section,
        "provider": provider.describe(),
        "review_providers": [critic_one.describe(), critic_two.describe()],
        "n_variants": args.variants,
        "layer_ordering": ORDERING, "layer_ordering_evidence": ORDERING_EVIDENCE,
        "execution_failures": result["execution_failures"],
        "document_analysis": result.get("document_analysis"),
        "artifacts_loaded": result["artifacts_loaded"],
        "register_size": result["register_size"],
        "n_findings": len(result["findings"]), "findings": result["findings"],
        "paragraphs": paragraphs, "call_ledger": calls, "summary": summary,
        "error": error,
    }
    _write_new(args.output, final + "\n")
    _write_new(args.report, json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary))
    return 1 if error or summary["incomplete"] else 0


def _cmd_rewrite_coarse_to_fine(args, text, result, make_provider):
    """Shipped default: one model identity revises sections through five ordered passes."""
    from . import coarse_to_fine
    if result["execution_failures"]:
        print(json.dumps({"error": "analysis execution failures", "failures": result["execution_failures"]}))
        return 1
    if not args.reference_corpus:
        raise SystemExit("rewrite requires --reference-corpus or DESLOP_REFERENCE_CORPUS")
    provider = make_provider(args.provider, args.model, args.fake_mode,
                             max_tokens=args.actor_max_tokens,
                             temperature=args.actor_temperature)
    final, report = coarse_to_fine.rewrite_document(
        text, result, provider, args.work_dir, args.reference_corpus,
        max_words=args.max_section_words, max_usd=args.max_usd,
        max_minutes=args.max_minutes, reference_mode=args.reference_mode,
        calibration=args.calibration)
    _write_new(args.output, final + "\n")
    _write_new(args.report, json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report["summary"]))
    return 0 if report["summary"]["complete"] else 1


def _cmd_rewrite_bounded(args, text, result, kit, make_provider):
    """Shipped default: the bounded sequence (see bounded.py)."""
    from . import bounded
    if result["execution_failures"]:
        print(json.dumps({"error": "analysis execution failures", "failures": result["execution_failures"]}))
        return 1
    if not args.reference_corpus:
        raise SystemExit("rewrite requires --reference-corpus or DESLOP_REFERENCE_CORPUS")
    actor = make_provider(args.provider, args.model, args.fake_mode,
                          max_tokens=args.actor_max_tokens, temperature=args.actor_temperature)
    if args.provider == "fake":
        critic_one = critic_two = actor
    else:
        critic_name = args.critic_provider or args.provider
        second_name = args.second_critic_provider or critic_name

        critic_model = args.critic_model or os.environ.get("DESLOP_CRITIC_MODEL")
        second_model = args.second_critic_model or os.environ.get("DESLOP_SECOND_CRITIC_MODEL")
        if not critic_model or not second_model:
            raise SystemExit("live mode requires --critic-model and --second-critic-model")
        if (critic_name, critic_model) == (second_name, second_model):
            raise SystemExit("the two independent review models must have distinct provider/model identities")
        critic_one = make_provider(critic_name, critic_model, args.fake_mode)
        critic_two = make_provider(second_name, second_model, args.fake_mode)
    historical = {}
    if args.historical_candidates:
        for line in Path(args.historical_candidates).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                historical.setdefault(int(row["paragraph"]), []).append(row["text"])
    run = bounded.Run(args.work_dir, max_usd=args.max_usd, max_minutes=args.max_minutes)
    identities = []
    for p in (actor, critic_one, critic_two):
        ident = p.caller_identity()
        if ident not in identities:
            identities.append(ident)
    for ident in identities:
        run.progress("-", None, "identity", ", ".join("%s=%s" % kv for kv in sorted(ident.items())))
    if args.max_usd is not None and args.provider != "fake" and not os.environ.get("DESLOP_INPUT_USD_PER_MILLION"):
        raise SystemExit("--max-usd needs per-token prices: set DESLOP_INPUT_USD_PER_MILLION and DESLOP_OUTPUT_USD_PER_MILLION")
    started = _now()
    final, paragraphs, whole = bounded.rewrite_document(
        text, result, actor, [critic_one, critic_two], run, args.reference_corpus, kit,
        planner=critic_one, section=_section(args.section), historical=historical,
        paragraph_workers=args.paragraph_workers, max_repairs=args.max_repairs)
    calls = run.ledger.summary()
    statuses = {}
    for p in paragraphs:
        statuses[p["status"]] = statuses.get(p["status"], 0) + 1
    incomplete = [p["paragraph"] for p in paragraphs if str(p["status"]).startswith("incomplete")]
    disp = {}
    for p in paragraphs:
        for d in (p.get("dispositions") or {}).values():
            disp[d["status"]] = disp.get(d["status"], 0) + 1
    summary = {
        "paragraphs": len(paragraphs),
        "rewritten": statuses.get("rewritten", 0),
        "kept_source": len(paragraphs) - statuses.get("rewritten", 0) - len(incomplete),
        "incomplete": len(incomplete), "incomplete_paragraphs": incomplete,
        "status_counts": statuses, "finding_dispositions": disp,
        "limit_reached": run.limit_reason, "calls": calls["calls"],
        "spend_usd_estimate": round(run.spend, 4), "unpriced_returned_calls": run.unpriced,
        "wall_seconds": round(__import__("time").time() - run.started),
        "whole_document_gate": whole.get("decision"),
        "complete": not incomplete and not run.limit_reason,
    }
    report = {
        "tool": "deslop", "version": __version__, "command": "rewrite", "pipeline": "bounded",
        "created_utc": _now(), "started_utc": started, "section": args.section,
        "actor": actor.describe(), "review_providers": [critic_one.describe(), critic_two.describe()],
        "caller_identities": identities,
        "n_candidates": bounded.N_CANDIDATES, "ordering": bounded.ORDER,
        "ordering_evidence": bounded.ORDERING_EVIDENCE,
        "document_analysis": result.get("document_analysis"),
        "artifacts_loaded": result["artifacts_loaded"], "register_size": result["register_size"],
        "n_findings": len(result["findings"]), "findings": result["findings"],
        "paragraphs": paragraphs, "whole_document_gate": whole, "call_ledger": calls,
        "summary": summary,
    }
    _write_new(args.output, final + "\n")
    _write_new(args.report, json.dumps(report, indent=2, ensure_ascii=False, default=sorted) + "\n")
    print("deslop finished: %d paragraphs, %d rewritten, %d kept as source, %d incomplete; %d calls; spend USD %.4f%s" % (
        summary["paragraphs"], summary["rewritten"], summary["kept_source"], summary["incomplete"],
        summary["calls"], summary["spend_usd_estimate"],
        ("; STOPPED: " + run.limit_reason) if run.limit_reason else ""), file=sys.stderr)
    print(json.dumps(summary))
    if run.limit_reason:
        return 2
    return 1 if incomplete else 0


def _ngram_status():
    import deslopper
    default_path = os.path.join(os.path.dirname(deslopper.__file__), "data", "artifacts",
                                "human_ngram_reference.json")
    path = os.environ.get("DESLOP_NGRAM_REF", default_path)
    return {"path_configured": bool(path), "exists": os.path.isfile(path)}


# Combined weight files for the four discourse classifiers, FCoref and the RST
# parser. Tokenizers, supporting models and language resources are additional.
DOWNLOAD_ESTIMATE = ("The six analysis checkpoints total about 6.6 GB on a fresh install. "
                     "Additional parser files are needed. Cached files are reused.")
NLTK_CORPORA = ("wordnet", "cmudict", "stopwords")


def _has_nltk_corpus(name):
    from nltk import data
    for suffix in ("", ".zip"):
        try:
            data.find(f"corpora/{name}{suffix}")
            return True
        except LookupError:
            pass
    return False


@contextmanager
def _progress(stage):
    print(stage, file=sys.stderr, flush=True)
    started = time.monotonic()
    finished = threading.Event()

    def report():
        while not finished.wait(30):
            print(f"{stage} ({int(time.monotonic() - started)} s elapsed)", file=sys.stderr, flush=True)

    worker = threading.Thread(target=report, daemon=True)
    worker.start()
    try:
        yield
    finally:
        finished.set()
        worker.join()


def cmd_doctor(args):
    # Model libraries sometimes print their own progress to stdout.
    with redirect_stdout(sys.stderr):
        info = _doctor_report(args.deep, args.config)
    print(json.dumps(info, indent=2))
    return 0 if info["full_mode_ready"] else 1


def _deep_validation(artifacts):
    parser_errors = {}
    print(DOWNLOAD_ESTIMATE, file=sys.stderr, flush=True)
    probe = ("Our method improves accuracy by 4.2 percentage points across three benchmarks. "
             "However, the gain does not hold for models below one billion parameters.")
    try:
        with _progress("Loading language parsers"):
            analyzer, analyzer_failure = make_analyzer()
        if analyzer_failure:
            raise RuntimeError(analyzer_failure["error"])
        parser_errors = dict(analyzer.engine.errors)
        if analyzer.engine.nlp is None:
            raise RuntimeError(parser_errors.get("spacy", "en_core_web_trf did not load"))
        reference, register = load_reference_register()
        with _progress("Running the full analysis on a sample paragraph"):
            result = analyze_document(
                probe, paper_id="doctor", analyzer=analyzer, artifacts=artifacts,
                reference=reference, register=register, section="results")
        result_summary = {
            "status": "fail" if result["execution_failures"] or parser_errors else "pass",
            "execution_failures": result["execution_failures"],
            "finding_sources": sorted({row["source"] for row in result["findings"]}),
            "findings": len(result["findings"]),
            "whole_document_analysis": result.get("document_analysis") is not None,
        }
    except Exception as exc:
        result_summary = {
            "status": "error", "error": "%s: %s" % (type(exc).__name__, exc)}
    return result_summary, parser_errors


def _doctor_report(deep, config_path):
    from ih_editor import config
    saved = config.load(config_path)
    assets = config.resolve_assets(saved)
    for name, filename in (("DESLOP_NGRAM_REF", "human_ngram.json"),
                           ("DESLOP_OPAQUE_MODIFIER_REF", "opaque_modifier_reference.json")):
        path = assets / "evidence" / filename
        if path.is_file():
            os.environ.setdefault(name, str(path))
    corpus = os.environ.get("DESLOP_REFERENCE_CORPUS")
    reference_paths = corpus.split(os.pathsep) if corpus else config.reference_paths(saved)
    info = {
        "version": __version__, "python": platform.python_version(),
        "core_source": CORE_SOURCE, "default_mode": "full",
        "default_variants": N_VARIANTS, "providers": {}, "core": {},
        "optional_backends": {}, "artifacts": {}, "human_ngram": _ngram_status(),
        "capability_register": {},
        "required_environment": {
            "DESLOP_REFERENCE_CORPUS": bool(os.environ.get("DESLOP_REFERENCE_CORPUS")),
            "DESLOP_HF_HOME": bool(os.environ.get("DESLOP_HF_HOME")),
        },
    }
    info["reference_corpus_found"] = bool(reference_paths) and all(
        Path(path).is_file() for path in reference_paths)
    for module in ["deslopper.paragraph_loop", "deslopper.native_rewrite",
                   "deslopper.preservation_contract", "deslopper.candidate_selector",
                   "deslopper.call_ledger", "deslopper.paragraph_plan",
                   "deslopper.example_retrieval"]:
        try:
            __import__(module)
            info["core"][module] = "ok"
        except Exception as exc:
            info["core"][module] = "FAILED: %s" % exc
    for name, cls in PROVIDERS.items():
        provider = cls()
        info["providers"][name] = ("ready (offline)" if name == "fake" else
                                   (provider.check() or ["configured"]))
    for module in OPTIONAL_PROBES:
        try:
            backend = __import__(module)
            if module == "torch" and not callable(getattr(backend.jit, "script", None)):
                raise AttributeError("torch.jit.script is missing in torch " + backend.__version__)
            info["optional_backends"][module] = "available"
        except Exception as exc:
            info["optional_backends"][module] = "unavailable: %s: %s" % (type(exc).__name__, exc)
    try:
        artifacts = load_artifacts()
        info["artifacts"] = {"loaded": sorted(artifacts), "count": len(artifacts)}
    except Exception as exc:
        info["artifacts"] = {"error": "%s: %s" % (type(exc).__name__, exc)}
    try:
        import deslopper
        register_path = os.path.join(os.path.dirname(deslopper.__file__), "data",
                                     "capability_register.json")
        rows = json.loads(Path(register_path).read_text(encoding="utf-8"))["rows"]
        info["capability_register"] = {
            "rows": len(rows),
            "implemented": sum(r.get("coverage") == "implemented" for r in rows),
        }
    except Exception as exc:
        info["capability_register"] = {"error": "%s: %s" % (type(exc).__name__, exc)}
    blockers = [k for k, value in info["core"].items() if value != "ok"]
    blockers.extend(module for module in REQUIRED_PROBES
                    if info["optional_backends"][module] != "available")
    for name in ("en_core_web_sm", "en_core_web_trf"):
        installed = importlib.util.find_spec(name) is not None
        info["spacy_model_" + name] = installed
        if not installed:
            blockers.append(f"{name} (python -m spacy download {name})")
    if info["optional_backends"]["nltk"] == "available":
        info["nltk_corpora"] = {name: _has_nltk_corpus(name) for name in NLTK_CORPORA}
        for name, found in info["nltk_corpora"].items():
            if not found:
                blockers.append(f"{name} (python -m nltk.downloader {name})")

    if info.get("capability_register", {}).get("rows") != 525:
        blockers.append("525-row capability register")
    if info.get("artifacts", {}).get("count", 0) < 19:
        blockers.append("bundled artifact plugins")
    if not info["human_ngram"]["exists"]:
        blockers.append("human n-gram reference")
    if not info["reference_corpus_found"]:
        blockers.append("reference corpus (deslopper fetch corpus or set DESLOP_REFERENCE_CORPUS)")

    info["first_run_downloads"] = DOWNLOAD_ESTIMATE
    info["deep_validation"] = {"status": "not_run"}
    if deep and blockers:
        info["deep_validation"] = {"status": "blocked", "blockers": list(blockers)}
    elif deep:
        info["deep_validation"], info["parser_errors"] = _deep_validation(artifacts)
    if deep and info["deep_validation"]["status"] in ("fail", "error"):
        blockers.append("deep full-suite validation")
    from deslopper.native_rewrite import CHAT_DERIVED_DATA_MESSAGE
    info["chat_derived_word_lists"] = CHAT_DERIVED_DATA_MESSAGE
    info["full_mode_ready"] = not blockers
    info["blockers"] = blockers
    return info


def cmd_setup(args):
    if args.download_models and not args.accept_model_licenses:
        raise SystemExit("--download-models requires --accept-model-licenses after reviewing README license notes")
    result = run_setup(args.reference_corpus, args.cache_dir,
                       ngram_output=args.ngram_output,
                       download=args.download_models)
    print(json.dumps(result, indent=2))
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="deslop", description="Academic ML Deslopper, strict full mode by default")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    analyze = sub.add_parser("analyze", help="analyze a complete document")
    analyze.add_argument("input")
    analyze.add_argument("--section", default="unknown", choices=SECTIONS)
    analyze.add_argument("--report")
    rewrite = sub.add_parser("rewrite", help="revise a complete document section by section through five coarse-to-fine passes")
    rewrite.add_argument("input")
    rewrite.add_argument("--output", required=True)
    rewrite.add_argument("--report", required=True)
    rewrite.add_argument("--work-dir", required=True,
                         help="durable checkpoint directory; rerunning resumes")
    rewrite.add_argument("--reference-corpus",
                         default=os.environ.get("DESLOP_REFERENCE_CORPUS"),
                         help="JSONL pre-2023 human corpus; or set DESLOP_REFERENCE_CORPUS")
    rewrite.add_argument("--section", default="unknown", choices=SECTIONS)
    rewrite.add_argument("--mode", default="full", choices=["full"])
    rewrite.add_argument("--reference-mode", choices=["academic_ml", "user", "combined"], default="academic_ml")
    rewrite.add_argument("--calibration")
    rewrite.add_argument("--variants", type=int, default=N_VARIANTS, choices=[3])
    rewrite.add_argument("--max-batch-chars", type=int, default=DEFAULT_BATCH_CHARS)
    rewrite.add_argument("--provider", required=True, choices=sorted(PROVIDERS),
                         help="model provider; use fake only for offline tests")
    rewrite.add_argument("--model")
    rewrite.add_argument("--critic-provider", choices=sorted(PROVIDERS))
    rewrite.add_argument("--critic-model")
    rewrite.add_argument("--second-critic-provider", choices=sorted(PROVIDERS))
    rewrite.add_argument("--second-critic-model")
    rewrite.add_argument("--fake-mode", default="safe",
                         choices=["safe", "corrupt", "empty", "error", "stall"])
    rewrite.add_argument("--region")
    rewrite.add_argument("--profile")
    rewrite.add_argument("--max-tokens", type=int, default=4096)
    rewrite.add_argument("--temperature", type=float, default=0.7,
                         help="reviewer and planner temperature")
    rewrite.add_argument("--actor-temperature", type=float, default=None,
                         help="actor temperature; the default omits it and uses the provider default")
    rewrite.add_argument("--actor-max-tokens", type=int, default=5000)
    rewrite.add_argument("--max-section-words", type=int, default=900,
                         help="maximum words per sequential editing section")
    rewrite.add_argument("--max-usd", type=float, default=None,
                         help="stop new model calls once estimated spend reaches this; result is marked incomplete")
    rewrite.add_argument("--max-minutes", type=float, default=None,
                         help="stop new model calls after this wall time; result is marked incomplete")
    rewrite.add_argument("--paragraph-workers", type=int, default=4,
                         help="paragraphs processed concurrently (each runs three candidates concurrently)")
    rewrite.add_argument("--max-repairs", type=int, default=3,
                         help="upper bound on targeted repairs per candidate; repair also stops on no progress")
    rewrite.add_argument("--historical-candidates",
                         help="optional JSONL of {paragraph, text} verified earlier rewrites to include in selection")
    rewrite.set_defaults(experimental_closure_loop=False)
    setup = sub.add_parser("setup", help="build the human n-gram reference and optionally download models")
    setup.add_argument("--reference-corpus", required=True)
    setup.add_argument("--cache-dir", required=True)
    setup.add_argument("--ngram-output")
    setup.add_argument("--download-models", action="store_true")
    setup.add_argument("--accept-model-licenses", action="store_true",
                       help="acknowledge the external model licenses listed in README")
    doctor = sub.add_parser("doctor", help="report exact full-mode dependencies and blockers")
    doctor.add_argument("--config", help="use reference paths from this project configuration")
    doctor.add_argument("--deep", action="store_true",
                        help="load models and execute every artifact on a known probe")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return {"analyze": cmd_analyze, "rewrite": cmd_rewrite,
            "setup": cmd_setup, "doctor": cmd_doctor}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
