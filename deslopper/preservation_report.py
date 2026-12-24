"""Preservation report over a batch of source and edited text pairs.

Formatting layer over preservation_contract.check and preservation_contract.operation_report.
It adds no rule or threshold.

Input: JSONL, one object per edit:
  {"id": "e1", "original": "...", "edited": "...", "operation": "replace_span", "deleted": "..."}
`operation` defaults to replace_span; `deleted` is required only for claim-set operations
(delete_sentence, delete_paragraph). With --meaning, cached entailment and embedding models are
loaded through meaning_backend.live_backends(); without them every meaning value is null.

Output: a Markdown table (one row per edit) plus totals; --json writes the full contract results.
Exit status: 0 when every edit is accepted without author review, 1 when any edit is vetoed,
3 when none is vetoed but at least one needs author review, 2 on a usage or input error.

Usage:
  deslop report EDITS.jsonl --out REPORT.md [--json RESULTS.json] [--meaning]
"""
import argparse
import errno
import json
import os
import tempfile
from collections import Counter

from . import preservation_contract as pc


def evaluate(rows, backends=None):
    results = []
    for i, r in enumerate(rows):
        rid = str(r.get("id", i))
        op = r.get("operation", "replace_span")
        try:
            res = pc.check(r["original"], r["edited"], op, deleted_text=r.get("deleted"), backends=backends)
            rep = pc.operation_report(r["original"], r["edited"], op)
        except (KeyError, ValueError) as e:
            results.append({"id": rid, "operation": op, "error": str(e)})
            continue
        results.append({"id": rid, "operation": op, "decision": res["decision"], "status": res["status"],
                        "rejected_categories": pc.rejected_categories(res),
                        "warning_categories": pc.warning_categories(res),
                        "author_review_required": res["author_review_required"],
                        "author_review_reasons": res["author_review_reasons"],
                        "length_ratio": rep["length_ratio"], "length_allowance": rep["length_allowance"],
                        "operation_fulfilled": rep["operation_fulfilled"],
                        "backend_values": res["backend_values"], "backend_status": res["backend_status"],
                        "problems": res["problems"], "warnings": res["warnings"]})
    return results


def _cell(v):
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        return ", ".join(str(x) for x in v)
    return str(v).replace("|", "/")


def render_markdown(results):
    status = Counter(r.get("status", "input_error") for r in results)
    review = sum(1 for r in results if r.get("author_review_required"))
    lines = ["# Preservation report", "",
             "Edits: %d. Accepted: %d. Vetoed by an exact check: %d. Author review (entailment warning): %d. "
             "Input errors: %d. Edits whose operation requires author confirmation: %d."
             % (len(results), status.get("accept", 0), status.get("veto", 0), status.get("author_review", 0),
                status.get("input_error", 0), review), "",
             "An accepted edit passed the listed checks. That does not prove the meaning was preserved; "
             "read every edit before using it.", "",
             "| id | operation | status | rejected categories | warnings | length ratio (allowance) | "
             "operation fulfilled | entailment | embedding cosine |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        if "error" in r:
            lines.append("| %s | %s | input error: %s | | | | | | |" % (_cell(r["id"]), _cell(r["operation"]),
                                                                       _cell(r["error"])))
            continue
        bv = r["backend_values"] or {}
        lines.append("| %s | %s | %s | %s | %s | %s (%s) | %s | %s | %s |" % (
            _cell(r["id"]), _cell(r["operation"]), _cell(r["status"]), _cell(r["rejected_categories"]),
            _cell(r["warning_categories"]), _cell(r["length_ratio"]), _cell(r["length_allowance"]),
            _cell(r["operation_fulfilled"]), _cell(bv.get("entailment")), _cell(bv.get("embedding_cosine"))))
    return "\n".join(lines) + "\n"


def _write_all_or_nothing(outputs):
    """Write every output or none. Each file is written to a temporary name in its own directory,
    then hard-linked to its final name, which fails if that name exists; on any failure every final
    file created so far is removed."""
    temps, done = [], []
    try:
        for path, text in outputs:
            fd, tmp = tempfile.mkstemp(prefix=".deslop_tmp_", dir=os.path.dirname(os.path.abspath(path)))
            temps.append(tmp)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
        for (path, _), tmp in zip(outputs, temps):
            os.link(tmp, path)
            done.append(path)
    except BaseException:
        for path in done:
            os.unlink(path)
        raise
    finally:
        for tmp in temps:
            if os.path.exists(tmp):
                os.unlink(tmp)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Preservation report over a batch of edits")
    ap.add_argument("edits", help="JSONL with id, original, edited, operation, deleted")
    ap.add_argument("--out", required=True, help="Markdown report path (refuses to overwrite)")
    ap.add_argument("--json", metavar="RESULTS")
    ap.add_argument("--meaning", action="store_true")
    a = ap.parse_args(argv)
    rows = []
    with open(a.edits, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    print("line %d is not JSON: %s" % (n, e))
                    return 2
    backends = None
    if a.meaning:
        from . import meaning_backend
        backends = meaning_backend.live_backends()
    for path in [a.out] + ([a.json] if a.json else []):
        if os.path.exists(path):
            raise FileExistsError(errno.EEXIST, "output exists", path)
    results = evaluate(rows, backends)
    outputs = [(a.out, render_markdown(results))]
    if a.json:
        outputs.append((a.json, json.dumps(results, indent=1, ensure_ascii=False)))
    _write_all_or_nothing(outputs)
    print(a.out)
    if any("error" in r for r in results):
        return 2
    if any(r["status"] == "veto" for r in results):
        return 1
    return 3 if any(r["status"] == "author_review" for r in results) else 0
