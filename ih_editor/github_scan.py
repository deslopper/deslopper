#!/usr/bin/env python3
"""Scan text against the pinned GitHub prose-pattern artifact.

Matches are findings for contextual review. This module does not replace text,
waive repeated wording, or decide that a scientific term is nontechnical.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path


def _pattern(term: str) -> re.Pattern[str]:
    parts = [re.escape(part) for part in term.split()]
    body = r"\s+".join(parts)
    left = r"(?<![A-Za-z0-9])" if term[:1].isalnum() else ""
    right = r"(?![A-Za-z0-9])" if term[-1:].isalnum() else ""
    return re.compile(left + body + right, re.IGNORECASE)


def scan(text: str, artifact_path: Path) -> list[dict]:
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    findings = []
    for entry in artifact["terms"]:
        term = entry["normalized"]
        matches = list(_pattern(term).finditer(text))
        if not matches:
            continue
        repositories = sorted({row["repository"] for row in entry["provenance"]})
        digest = hashlib.sha256((term + "|" + ",".join(repositories)).encode()).hexdigest()[:16]
        findings.append(
            {
                "id": f"github_slop_lists:{digest}",
                "family": "lexical",
                "source": "github_slop_lists",
                "key": term,
                "kind": "style",
                "status": None,
                "disposition_reason": None,
                "evidence_strength": max(
                    [
                        float(row.get("evidence", {}).get("lift", 0) or 0)
                        for row in entry["provenance"]
                    ]
                    or [0]
                ),
                "anchor": f"github_slop_lists:{digest}",
                "text": matches[0].group(0),
                "span": matches[0].group(0),
                "raw": {
                    "normalized_term": term,
                    "raw_forms": entry["raw_forms"],
                    "repositories": repositories,
                    "repository_categories": entry["repository_categories"],
                    "occurrence_count": len(matches),
                    "occurrences": [
                        {"start": match.start(), "end": match.end(), "text": match.group(0)}
                        for match in matches
                    ],
                    "provenance": entry["provenance"],
                    "artifact_sha256": hashlib.sha256(artifact_path.read_bytes()).hexdigest(),
                },
                "relation": term,
                "applicability": "actionable",
                "applicability_evidence": "Pinned GitHub source match; contextual technical-term review still required",
            }
        )
    return findings


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--text", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = scan(args.text.read_text(encoding="utf-8"), args.artifact)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"findings": len(result), "output": str(args.output)}))
