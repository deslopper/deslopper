#!/usr/bin/env python3
"""Per-sentence slop diagnosis.

Entry point: `python -m deslopper check`. It answers, for each sentence, what specifically makes it
read as machine written, and how the author could build it instead. Rewriting is done by
`deslop rewrite` (full mode), not by this command.

    python -m deslopper check main.tex --top 25
    python -m deslopper check --sentence "correction can improve executed control when ..."
    python -m deslopper check main.tex --json report.json

What V3 adds over V2:
  V2  210 document-level measurements against published papers and machine prose
  V3  per-sentence root causes and an empirically scored term list with tiers

Reliability, stated in every report: the small-reference style profile rests on a few published
reference papers, so the effective sample size is the number of papers, not paragraphs. Directions are usable, exact values are
not. 118 of 207 measurements failed a leave-one-paper-out stability check and are excluded.
"""

import argparse
import json
import os
import sys

from . import extract  # noqa: E402
from .parser_features import Engine  # noqa: E402
from .sentence_diagnose import diagnose_document  # noqa: E402
from .self_sabotage import section_bucket, REFUTED_FAMILIES  # noqa: E402

DEFAULT_CORPUS = None  # optional JSONL of reference paragraphs ({"side": "own", "text": ...})

SEVERITY_WORD = {0: "keep", 1: "minor", 2: "worth fixing", 3: "clear", 4: "strong"}


def wrap(text, width=76, indent=""):
    out, line = [], ""
    for word in str(text).split():
        if len(line) + len(word) + 1 > width:
            out.append(indent + line)
            line = word
        else:
            line = f"{line} {word}".strip()
    if line:
        out.append(indent + line)
    return out


def print_sentence(item, rank, show_rewrite=None):
    sev = item["severity_total"]
    print("=" * 80)
    print(f"#{rank}   sentence {item['index']}   {item['words']} words   "
          f"severity {sev}")
    print("=" * 80)
    for line in wrap(item["text"], 76, "  "):
        print(line)
    print()
    for d in item["diagnoses"]:
        tag = SEVERITY_WORD.get(d["severity"], "?")
        rid = d.get("rule_id") or "?"
        provenance = d.get("provenance") or "provenance unavailable"
        print(f"  [{tag}] {rid}: {d['root_cause']}")
        print(f"      evidence class: {provenance}")
        if d["span"]:
            print(f"      in: {d['span'][:120]}")
        for line in wrap(d["why"], 72, "      "):
            print(line)
        print("      fix:")
        for line in wrap(d["rewrite_strategy"], 72, "        "):
            print(line)
        if d.get("measured_support"):
            for line in wrap("basis: " + d["measured_support"], 72, "      "):
                print(line)
        print()
    for d in item["do_not_change"]:
        print(f"  [keep] {d['root_cause']}: {d['span']}")
        for line in wrap(d["why"], 72, "      "):
            print(line)
        print()
    if show_rewrite:
        if "error" in show_rewrite:
            print(f"  rewrite unavailable: {show_rewrite['error']}")
        else:
            for key, label in (("option_1", "OPTION 1, smallest change"),
                               ("option_2", "OPTION 2, restructured")):
                if show_rewrite.get(key):
                    print(f"  {label}:")
                    for line in wrap(show_rewrite[key], 72, "    "):
                        print(line)
                    probs = show_rewrite.get(key + "_problems") or []
                    if probs:
                        print(f"    REJECTED, protected material changed: {probs}")
                    print()
            if show_rewrite.get("what_changed"):
                print("  what changed:")
                for line in wrap(show_rewrite["what_changed"], 72, "    "):
                    print(line)
                print()
    print()


def summarize(results):
    from collections import Counter
    causes = Counter()
    for item in results:
        for d in item["diagnoses"]:
            causes[d["root_cause"]] += 1
    return causes

def print_source_comparison(comparison, source_path):
    print("=" * 80)
    print("SOURCE COMPARISON")
    print("=" * 80)
    print(f"original: {source_path}")
    print(f"original words: {comparison['source_words']}; candidate words: "
          f"{comparison['candidate_words']}")
    diagnoses = comparison.get("diagnoses", [])
    if not diagnoses:
        print("No D1, D6, D7 or D9 source-dependent movement detected.")
        print()
        return
    for d in diagnoses:
        print(f"\n  [{d['rule_id']}] {d['label']}  severity {d['severity']}")
        print(f"      status: {d['status']}")
        for line in wrap("difference: " + json.dumps(d['difference'], ensure_ascii=True),
                         72, "      "):
            print(line)
        for line in wrap("evidence: " + d['evidence'], 72, "      "):
            print(line)
        print("      correction:")
        for line in wrap(d['correction'], 72, "        "):
            print(line)
    print()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", help="a .tex, .md, .txt or .pdf file")
    ap.add_argument("--source", default=None,
                    help="original file before rewriting. Enables D1/D6 source evidence and "
                         "the source-required D7/D9 checks. Candidate and source must use "
                         "the same file format")
    ap.add_argument("--sentence", help="diagnose one sentence given directly")
    ap.add_argument("--top", type=int, default=20,
                    help="how many worst sentences to show")
    ap.add_argument("--rewrite", action="store_true",
                    help="generate rewrite alternatives, one provider call per sentence; every "
                         "alternative is checked by the preservation contract")
    ap.add_argument("--rewrite-provider", choices=["bedrock"], default="bedrock",
                    help="rewrite provider adapter (see deslopper/bedrock_provider.py)")
    ap.add_argument("--rewrite-model", default=None)
    ap.add_argument("--corpus", default=DEFAULT_CORPUS,
                    help="reference paragraphs (unused in the public build)")
    ap.add_argument("--min-severity", type=int, default=2)
    ap.add_argument("--json", metavar="FILE")
    ap.add_argument("--pdf-filter", choices=["draft", "corpus", "all"], default="draft")
    ap.add_argument("--no-coref", action="store_true")
    ap.add_argument("--no-stanza", action="store_true")
    ap.add_argument("--no-benepar", action="store_true")
    ap.add_argument("--engine", choices=["v3", "v6", "v7"], default="v7",
                    help="v7 (default) also profiles the whole text with the newest feature engine "
                         "(v5 layer, processing-difficulty and colon/wh-cleft role keys, and the struct_* "
                         "paragraph diagnostics) and stores the values under document_features in --json. "
                         "v6 omits the struct_* keys. v3 reproduces the earlier output exactly")
    ap.add_argument("--section", default=None,
                    help="force the section bucket when checking a single sentence: "
                         "abstract, introduction, related_work, method, results, "
                         "discussion, limitations")
    ap.add_argument("--show-refuted", action="store_true",
                    help="list the self-sabotage families that were tested and refuted")
    args = ap.parse_args(argv)
    if args.rewrite:
        sys.stderr.write("--rewrite is not part of the public build. Use `deslop rewrite FILE --provider PROVIDER`.\n")
        return 2

    if args.show_refuted:
        print("Self-sabotage families tested and REFUTED, no detector built for them:")
        for name, evidence in REFUTED_FAMILIES.items():
            print(f"  {name}: {evidence}")
        print()

    if args.show_refuted and not args.path and not args.sentence:
        return 0
    if not args.path and not args.sentence:
        ap.error("give a file or --sentence")
    if args.source and args.sentence:
        ap.error("--source compares two files and cannot be combined with --sentence")
    if args.source and not args.path:
        ap.error("--source requires the candidate file as the positional path")

    engine_cls = Engine
    if args.engine == "v6":
        from .features_v6 import EngineV6 as engine_cls
    elif args.engine == "v7":
        from .features_v7 import EngineV7 as engine_cls
    engine = engine_cls(want_coref=not args.no_coref, want_stanza=not args.no_stanza,
                        want_benepar=not args.no_benepar)
    status = engine.status()
    print(f"backends: {json.dumps(status['loaded'])}")
    if status["failed"]:
        print(f"unavailable: {json.dumps(status['failed'])}")

    if args.sentence:
        text = args.sentence
        source = "given sentence"
    else:
        text, raw, kind, _, counts = extract.load(args.path,
                                                  pdf_filter_mode=args.pdf_filter)
        source = f"{os.path.basename(args.path)} ({kind})"
        if kind == "pdf":
            print(f"PDF extraction: {counts['paragraphs_kept']} of "
                  f"{counts['paragraphs_found']} paragraphs kept, filter "
                  f"{counts['filter_mode']}")

    document_features = None
    if args.engine in ("v6", "v7"):
        document_features = engine.profile(text)
        measured = [k for k in document_features if not k.startswith("_")]
        nulls = sum(1 for k in measured if document_features[k] is None)
        print(f"document measurements (engine {args.engine}): {len(measured)} keys, {nulls} null with a stated reason")

    source_comparison = None
    if args.source:
        source_text, _, source_kind, _, source_counts = extract.load(
            args.source, pdf_filter_mode=args.pdf_filter)
        if source_kind != kind:
            ap.error(f"candidate is {kind}, source is {source_kind}. Compare the same "
                     "format so extraction differences do not masquerade as style changes")
        from .source_compare import compare as compare_with_source
        source_comparison = compare_with_source(engine, source_text, text)
        print()
        print_source_comparison(source_comparison, args.source)

    if args.sentence:
        doc = engine.nlp(text[:400000])
        results = diagnose_document(doc, section=(args.section or "unknown"),
                                    raw_text=args.sentence)
    else:
        # Walk sections so each sentence is judged against its own section norm. A
        # volunteered caveat is correct practice in a discussion and a liability in an
        # abstract, and published papers carry zero of them in 189 abstracts.
        strip = extract.strip_latex if kind == "latex" else (
            extract.strip_markdown if kind == "markdown" else None)
        results = []
        if strip is not None:
            with open(args.path, "r", encoding="utf-8", errors="replace") as fh:
                whole = fh.read()
            if kind == "latex":
                whole = extract.inline_inputs(
                    whole, os.path.dirname(os.path.abspath(args.path)))
            chunks = extract.split_sections(whole, kind)
            offset = 0
            per_section = []
            for title, _depth, chunk in chunks:
                sub, _s, _c = strip(chunk)
                if len(sub.split()) < 20:
                    continue
                bucket = section_bucket(title)
                sdoc = engine.nlp(sub[:200000])
                part = diagnose_document(sdoc, section=bucket, raw_text=chunk)
                for item in part:
                    item["index"] += offset
                    item["section_title"] = title
                offset += len(part)
                per_section.append((title, bucket, len(part)))
                results.extend(part)
            print()
            print("sections walked, each judged against its own published norm:")
            for title, bucket, n in per_section:
                print(f"  {n:>4} sentences   {bucket:<14} {title[:46]}")
        if not results:
            doc = engine.nlp(text[:400000])
            results = diagnose_document(doc, section=(args.section or "unknown"),
                                        raw_text=(raw if not args.sentence else args.sentence))

    total_sent = len(results)
    flagged = [r for r in results if r["severity_total"] >= args.min_severity]
    flagged.sort(key=lambda r: -r["severity_total"])

    print()
    print(f"source: {source}")
    print(f"{total_sent} sentences, {len(flagged)} with at least one defect at severity "
          f"{args.min_severity} or above")
    print()
    print("Most frequent root causes across the whole text:")
    for cause, n in summarize(results).most_common(12):
        print(f"  {n:>4}  {cause}")
    print()
    print("The small-reference style profile behind these judgements rests on a few papers, so read the")
    print("directions and not the exact values. 118 of 207 measurements were excluded for")
    print("failing a leave-one-paper-out stability check.")
    print()

    shown = flagged[: args.top]
    rewrites = {}
    for rank, item in enumerate(shown, 1):
        print_sentence(item, rank, rewrites.get(item["index"]))

    if args.json:
        payload = {"source": source, "original_source": args.source,
                   "source_comparison": source_comparison,
                   "backends": status,
                   "n_sentences": total_sent, "n_flagged": len(flagged),
                   "cause_counts": dict(summarize(results)),
                   "sentences": results,
                   "rewrites": {str(k): v for k, v in rewrites.items()}}
        if args.engine in ("v6", "v7"):
            payload["engine"] = args.engine
            payload["document_features"] = document_features
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, default=str)
        print(f"JSON written to {args.json}")


if __name__ == "__main__":
    main()
