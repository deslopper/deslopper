"""Whole-document full analysis through the vendored full-mode core.

Every paragraph is analysed with ``paragraph_loop.collect_all_findings``: the parser
analyzer (engine v7, sentence rules, structure), quick scan, word lists, vocabulary
contrast, engine measurements against the bundled pre-2023 human reference, every
bundled artifact plugin and numeric modifiers. Finding ids are the core's stable ids
(source, key, paper id, paragraph index, anchor), never span text. Nothing is cut by
top-k. Every execution failure (analyzer setup, a paragraph, an artifact) is recorded.
"""
import json
import os
import re

from deslopper import native_rewrite as nr
from deslopper import paragraph_loop as pl
from deslopper.artifacts import load_artifacts

HERE = os.path.dirname(nr.__file__)


def split_paragraphs(text):
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def load_reference_register():
    """Bundled pre-2023 human reference and the implemented engine-capability register."""
    with open(os.path.join(HERE, "data", "artifacts", "engine_dims.json"), encoding="utf-8") as fh:
        reference = json.load(fh)["data"]["reference"]
    register, _other = nr.implemented_engine_capabilities()
    return reference, register


def make_analyzer():
    """Real parser analyzer. Returns (analyzer, failure_record_or_None)."""
    try:
        return nr.SuiteAnalyzer(), None
    except Exception as exc:
        return None, {"stage": "analyzer_setup", "error": "%s: %s" % (type(exc).__name__, exc)}


def analyze_paragraph(text, whole_paper, paper_id, index, analyzer, reference, register,
                      artifacts, paper_terms, section=None):
    from deslopper import preservation_contract
    context = {
        "whole_paper": whole_paper,
        "paragraph_index": index,
        "nlp": analyzer.engine.nlp,
        "protected": [span for _kind, span in preservation_contract.protected_spans(
            text, preservation_contract.load_rules())],
    }
    analysis, rows = pl.collect_all_findings(
        text, analyzer, paper_id, index, section=section, reference=reference,
        register=register, artifacts=artifacts, context=context, paper_terms=paper_terms)
    for row in rows:
        if row.get("source") in {"engine_dims", "function_word_delta"} and row.get("status") not in {"resolved", "inapplicable"}:
            row["status"] = "inapplicable"
            row["disposition_reason"] = (
                "aggregate measurement retained as corroborating evidence; it cannot command a standalone edit")
    return analysis, rows


def analyze_document(text, paper_id="paper", analyzer=None, artifacts=None,
                     reference=None, register=None, section=None):
    paragraphs = split_paragraphs(text)
    failures = []
    if analyzer is None:
        analyzer, fail = make_analyzer()
        if fail:
            failures.append(fail)
    if reference is None or register is None:
        try:
            reference, register = load_reference_register()
        except Exception as exc:
            failures.append({"stage": "reference_register", "error": "%s: %s" % (type(exc).__name__, exc)})
            reference = register = None
    if artifacts is None:
        try:
            artifacts = load_artifacts()
        except Exception as exc:
            failures.append({"stage": "artifacts", "error": "%s: %s" % (type(exc).__name__, exc)})
            artifacts = {}
    paper_terms = pl.paper_vocabulary(text)
    document_summary = None
    if analyzer is not None:
        try:
            document_analysis = nr.analyze_passage(
                text, analyzer, mode="strengthened", section=section or "unknown")
            document_summary = {
                "sentence_findings": len(document_analysis.get("sentence_findings") or []),
                "structure_findings": len(document_analysis.get("structure_findings") or []),
                "quick_scan_findings": len(document_analysis.get("scan") or []),
                "word_list_terms": len(document_analysis.get("word_hits") or {}),
                "vocabulary_findings": len(document_analysis.get("vocab") or []),
                "feature_count": len(document_analysis.get("features") or {}),
                "terms": nr.term_list(text),
            }
        except Exception as exc:
            failures.append({"stage": "whole_document_analysis",
                             "error": "%s: %s" % (type(exc).__name__, exc)})
    findings, per_paragraph = [], []
    for pi, para in enumerate(paragraphs):
        if analyzer is None:
            failures.append({"stage": "paragraph", "paragraph": pi, "error": "no analyzer"})
            per_paragraph.append({"paragraph": pi, "status": "analysis_failed"})
            continue
        try:
            _a, rows = analyze_paragraph(para, text, paper_id, pi, analyzer, reference,
                                         register, artifacts, paper_terms, section)
        except Exception as exc:
            failures.append({"stage": "paragraph", "paragraph": pi,
                             "error": "%s: %s" % (type(exc).__name__, exc)})
            per_paragraph.append({"paragraph": pi, "status": "analysis_failed"})
            continue
        for r in rows:
            r["paragraph"] = pi
            if r.get("status") == "author_review" and r.get("key") == "artifact_error":
                failures.append({"stage": "artifact", "paragraph": pi, "source": r["source"],
                                 "error": r.get("text")})
        findings.extend(rows)
        by_source = {}
        for r in rows:
            by_source[r["source"]] = by_source.get(r["source"], 0) + 1
        per_paragraph.append({"paragraph": pi, "status": "ok", "n_findings": len(rows),
                              "by_source": by_source})
    return {"paper_id": paper_id, "paragraphs": paragraphs, "findings": findings,
            "per_paragraph": per_paragraph, "execution_failures": failures,
            "document_analysis": document_summary,
            "artifacts_loaded": sorted(artifacts or {}),
            "reference_loaded": reference is not None, "register_size": len(register or [])}


def human_reference_distance(rows):
    """Sum of human-SD deviations of pending engine measurements; smaller is closer to human."""
    return round(sum(float(r.get("evidence_strength", 0)) for r in rows
                     if r["source"] == "engine_dims"), 6)
