"""One continuous coarse-to-fine editor for complete documents.

The complete document is analyzed once. Sections are revised in order through five
passes by one model identity. Every pass receives the whole current document, the
current section, all findings mapped to that section, pre-2023 examples and the
history of earlier passes. Checkpoints make the run resumable.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import time

from deslopper.example_retrieval import ExampleCorpus, render_examples


def _load_examples(reference_corpus) -> list[dict]:
    """Load three complete paragraphs from JSONL or one or more SQLite references."""
    paths = [Path(value) for value in str(reference_corpus).split(os.pathsep) if value]
    selected = []
    for path in paths:
        if path.suffix.lower() in {".sqlite", ".db"}:
            import sqlite3
            connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
            connection.row_factory = sqlite3.Row
            try:
                rows = connection.execute(
                    "SELECT collection,doc_id,era,field,text,paragraph_index FROM paragraphs "
                    "WHERE length(text) >= 200 ORDER BY doc_id,paragraph_index").fetchall()
            finally:
                connection.close()
            seen = set()
            for row in rows:
                if row["doc_id"] in seen or not (40 <= len(row["text"].split()) <= 240):
                    continue
                seen.add(row["doc_id"])
                selected.append(dict(row, n_words=len(row["text"].split())))
                if len(seen) >= 3:
                    break
        else:
            selected.extend(ExampleCorpus.load(str(path)).retrieve(k_papers=3, per_paper=1))
    distinct = []
    seen = set()
    for row in selected:
        key = (row.get("collection"), row.get("doc_id"), row.get("paragraph_index"))
        if key not in seen:
            distinct.append(row); seen.add(key)
    if len({row.get("doc_id") for row in distinct}) < 3:
        raise ValueError("reference corpus must provide complete paragraphs from at least three documents")
    return distinct
from .bounded import Run, hard_check, parse_json

PASSES = [
    ("argument_structure", "Improve the section's purpose, claim order, evidence placement and argument structure."),
    ("grounded_clarification", "Resolve cold-reader ambiguity using only facts supported by the complete document."),
    ("discourse_flow", "Improve cohesion, subject flow, transitions and given-to-new ordering across the section."),
    ("sentence_construction", "Improve clause structure, dependencies, rhythm and sentence construction."),
    ("word_choice", "Revise concrete flagged words and phrases using the human examples. Then perform two deliberate factual checks."),
]


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_new(path: Path, text: str):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def split_sections(text: str, max_words: int = 900) -> list[dict]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    sections, current, first, words = [], [], 0, 0
    for index, paragraph in enumerate(paragraphs):
        count = len(paragraph.split())
        heading = bool(re.match(r"^(?:#{1,6}\s+|\\(?:section|subsection|subsubsection)\b)", paragraph))
        if current and (heading or words + count > max_words):
            sections.append({"index": len(sections), "first_paragraph": first,
                             "paragraphs": current, "text": "\n\n".join(current)})
            current, first, words = [], index, 0
        current.append(paragraph); words += count
    if current:
        sections.append({"index": len(sections), "first_paragraph": first,
                         "paragraphs": current, "text": "\n\n".join(current)})
    return sections


def _section_findings(analysis: dict, section: dict) -> list[dict]:
    first = section["first_paragraph"]
    last = first + len(section["paragraphs"])
    return [row for row in analysis.get("findings", [])
            if first <= int(row.get("paragraph", -1)) < last]


def _prompt(document: str, source_section: str, current_section: str, findings: list,
            examples: list, pass_name: str, instruction: str, history: list) -> str:
    return (
        "Deslopper coarse-to-fine section revision.\n"
        "You are the same editor throughout five ordered passes. Edit only CURRENT SECTION and return JSON only: "
        "{\"text\":\"complete revised section\",\"changes\":[\"concrete changes\"],"
        "\"findings_addressed\":[\"stable ids\"],\"findings_retained\":[{\"id\":\"...\",\"reason\":\"...\"}],"
        "\"factual_check_one\":\"pass or exact problem\",\"factual_check_two\":\"pass or exact problem\"}.\n"
        "Preserve every claim, number, name, citation, equation, negation, condition, qualifier, comparison and result direction. "
        "Use the complete document as factual context. Added clarification must be directly supported by it. "
        "Do not use AI-detector scores to choose wording. Do not use em dashes or en dashes. "
        "Keep all earlier evidence-backed improvements unless correcting a factual or grammatical conflict.\n\n"
        "ACTIVE PASS: " + pass_name + "\nINSTRUCTION: " + instruction + "\n\n"
        "PASS HISTORY:\n" + json.dumps(history, ensure_ascii=False) + "\n\n"
        "SOURCE SECTION:\n" + source_section + "\n\n"
        "CURRENT SECTION:\n" + current_section + "\n\n"
        "COMPLETE DOCUMENT:\n" + document + "\n\n"
        "CURRENT FINDINGS:\n" + json.dumps(findings, ensure_ascii=False) + "\n\n"
        "PRE-2023 HUMAN EXAMPLES:\n" + render_examples(examples) + "\n")


def _markdown_report(summary: dict) -> str:
    lines = ["# Deslopper run", "", "## Summary", "",
             "| Item | Value |", "|---|---:|",
             "| Sections | %d |" % summary["sections"],
             "| Sections changed | %d |" % summary["sections_changed"],
             "| Model calls | %d |" % summary["calls"],
             "| Complete | %s |" % ("yes" if summary["complete"] else "no"), ""]
    if summary.get("problems"):
        lines += ["## Items requiring review", ""] + ["- " + str(x) for x in summary["problems"]]
    return "\n".join(lines) + "\n"


def rewrite_document(document: str, analysis: dict, provider, work_dir: str | Path,
                     reference_corpus: str | Path, max_words: int = 900,
                     max_usd=None, max_minutes=None, reference_mode: str = "academic_ml",
                     calibration=None, score_function=None) -> tuple[str, dict]:
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    sections_dir = work / "sections"
    sections_dir.mkdir(exist_ok=True)
    run = Run(str(work), max_usd=max_usd, max_minutes=max_minutes)
    examples = _load_examples(reference_corpus)
    if score_function is None:
        from ih_editor import slop_index
        from deslopper.native_rewrite import SuiteAnalyzer
        from deslopper.artifacts.plugins.discourse_models import RSTArtifact
        coefficients = slop_index.load_coefficients()
        analyzer = SuiteAnalyzer(want_benepar=False, use_gpu=False)
        rst_parser = RSTArtifact()._parser()
        custom = (json.loads(Path(calibration).read_text(encoding="utf-8"))
                  if calibration else None)
        def score_function(value):
            measured = slop_index.extract_features(value, coefficients, analyzer, rst_parser)
            return slop_index.score_features(measured["features"], measured["words"],
                                             coefficients, custom, reference_mode)
    sections = split_sections(document, max_words)
    current_sections = [row["text"] for row in sections]
    section_reports, problems = [], []

    for section in sections:
        index = section["index"]
        folder = sections_dir / ("section_%04d" % index)
        folder.mkdir(exist_ok=True)
        source = section["text"]
        current = source
        findings = _section_findings(analysis, section)
        history = []
        source_path = folder / "source.txt"
        if not source_path.exists():
            _write_new(source_path, source + "\n")
            _write_new(folder / "findings.json", json.dumps(findings, indent=2, ensure_ascii=False) + "\n")
            _write_new(folder / "retrieval.json", json.dumps(examples, indent=2, ensure_ascii=False) + "\n")
        for pass_index, (name, instruction) in enumerate(PASSES, 1):
            checkpoint = folder / ("pass_%02d_%s.json" % (pass_index, name))
            before_hash = _sha(current)
            if checkpoint.exists():
                saved = json.loads(checkpoint.read_text(encoding="utf-8"))
                if saved.get("before_sha256") == before_hash and saved.get("status") == "complete":
                    current = saved["text"]
                    history.append({"pass": name, "changes": saved.get("changes", []),
                                    "text_sha256": saved["text_sha256"]})
                    continue
            complete_document = "\n\n".join(current_sections[:index] + [current] + current_sections[index + 1:])
            prompt = _prompt(complete_document, source, current, findings, examples, name, instruction, history)
            raw, error = run.call(provider, prompt, "coarse_to_fine_" + name,
                                  "section_%04d" % index, pass_index, index * 100 + pass_index)
            parsed = parse_json(raw) if raw else {}
            candidate = str(parsed.get("text") or "").strip()
            status = "complete" if candidate else "incomplete"
            if not candidate:
                candidate = current
                problems.append("section %d pass %s: %s" % (index + 1, name, error or "model returned no section"))
            row = {"section": index, "pass": name, "status": status,
                   "before_sha256": before_hash, "text": candidate,
                   "text_sha256": _sha(candidate), "changes": parsed.get("changes", []),
                   "findings_addressed": parsed.get("findings_addressed", []),
                   "findings_retained": parsed.get("findings_retained", []),
                   "factual_check_one": parsed.get("factual_check_one"),
                   "factual_check_two": parsed.get("factual_check_two"), "error": error}
            temporary = checkpoint.with_name(checkpoint.name + ".tmp")
            temporary.write_text(json.dumps(row, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(temporary, checkpoint)
            current = candidate
            history.append({"pass": name, "changes": row["changes"], "text_sha256": row["text_sha256"]})
        current_sections[index] = current
        check = hard_check(source, current)
        if check["decision"] != "accept":
            problems.append({"section": index + 1, "preservation": check["problems"]})
        final_path = folder / "final.txt"
        if not final_path.exists():
            _write_new(final_path, current + "\n")
        try:
            source_score = score_function(source)
            final_score = score_function(current)
            score_error = None
        except Exception as exc:
            source_score = final_score = None
            score_error = "%s: %s" % (type(exc).__name__, exc)
            problems.append("section %d score: %s" % (index + 1, score_error))
        section_reports.append({"section": index, "source_sha256": _sha(source),
                                "final_sha256": _sha(current), "changed": current != source,
                                "passes": history, "preservation": check,
                                "source_slop_index": source_score,
                                "final_slop_index": final_score,
                                "score_error": score_error,
                                "finding_ids": [row.get("id") for row in findings]})

    final = "\n\n".join(current_sections)
    whole_check = hard_check(document, final)
    if whole_check["decision"] != "accept":
        problems.append({"whole_document": whole_check["problems"]})
    summary = {"sections": len(sections),
               "sections_changed": sum(row["changed"] for row in section_reports),
               "calls": run.calls, "spend_usd_estimate": round(run.spend, 4),
               "limit_reached": run.limit_reason, "problems": problems,
               "whole_document_preservation": whole_check,
               "complete": not problems and not run.limit_reason and final != document}
    report = {"schema_version": 1, "workflow": "coarse_to_fine_revision",
              "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "source_sha256": _sha(document), "final_sha256": _sha(final),
              "passes": [name for name, _instruction in PASSES],
              "sections": section_reports, "summary": summary,
              "call_ledger": run.ledger.summary()}
    report_path = work / "report.json"
    if not report_path.exists():
        _write_new(report_path, json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        _write_new(work / "report.md", _markdown_report(summary))
    return final, report
