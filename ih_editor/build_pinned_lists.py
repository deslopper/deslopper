#!/usr/bin/env python3
"""Build the pinned GitHub-derived prose-pattern artifact.

Repository content is treated as data. A match is evidence for contextual review,
not an automatic replacement or a reason to alter a technical term.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import unicodedata
from collections import defaultdict
from pathlib import Path

SOURCES = {
    "load-bearing": {
        "url": "https://github.com/louisabraham/load-bearing",
        "file": "analysis.js",
        "license_file": "LICENSE",
        "license": "MIT",
        "category": "load_bearing_arriving_cluster_word",
    },
    "claudeisms": {
        "url": "https://github.com/archiewood/claudeisms",
        "file": "claudeisms.csv",
        "license_file": None,
        "license": "not_declared_in_repository",
        "category": "claude_session_stackoverflow_ratio_word",
    },
    "claudisms": {
        "url": "https://github.com/wespomeroyny/claudisms",
        "file": "claudisms.json",
        "license_file": "LICENSE",
        "license": "CC0-1.0",
        "category": "curated_claudism_alias",
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def commit(repo: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()


def load_load_bearing(repo: Path) -> list[dict]:
    path = repo / SOURCES["load-bearing"]["file"]
    raw = path.read_text(encoding="utf-8")
    prefix = "window.ANALYSIS = "
    if not raw.startswith(prefix) or not raw.endswith(";\n"):
        raise ValueError("unexpected load-bearing analysis.js wrapper")
    data = json.loads(raw[len(prefix) : -2])
    leads = [component for component in data["components"] if component.get("lead")]
    if len(leads) != 1:
        raise ValueError(f"expected one arriving component, found {len(leads)}")
    lead = leads[0]
    if len(lead["word_list"]) != len(lead["word_lift"]):
        raise ValueError("load-bearing words and lifts have different lengths")
    return [
        {
            "raw": word,
            "source_record_id": f"lead:{position}",
            "source_category": SOURCES["load-bearing"]["category"],
            "evidence": {
                "lift": lift,
                "lead_component": True,
                "analysis_generated": data["generated"],
                "corpus_documents": data["documents"],
            },
        }
        for position, (word, lift) in enumerate(
            zip(lead["word_list"], lead["word_lift"]), 1
        )
    ]


def load_archiewood(repo: Path) -> list[dict]:
    path = repo / SOURCES["claudeisms"]["file"]
    rows = []
    with path.open(encoding="utf-8", newline="") as stream:
        for position, row in enumerate(csv.DictReader(stream), 1):
            word = row.get("word", "").strip()
            if not word:
                continue
            rows.append(
                {
                    "raw": word,
                    "source_record_id": f"csv:{position}",
                    "source_category": SOURCES["claudeisms"]["category"],
                    "evidence": {
                        key: row.get(key, "")
                        for key in (
                            "n",
                            "sessions",
                            "claude_pm",
                            "you_pm",
                            "so_pm",
                            "eng_pm",
                            "vs_so",
                            "so_is_floor",
                        )
                    },
                }
            )
    return rows


def load_wespomeroy(repo: Path) -> list[dict]:
    path = repo / SOURCES["claudisms"]["file"]
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for entry in data["terms"]:
        aliases = entry.get("aliases") or [entry["term"]]
        for position, alias in enumerate(aliases, 1):
            rows.append(
                {
                    "raw": alias,
                    "source_record_id": f"{entry['id']}:{position}",
                    "source_category": entry.get("category")
                    or SOURCES["claudisms"]["category"],
                    "evidence": {
                        "entry_id": entry["id"],
                        "canonical_term": entry["term"],
                        "level": entry.get("level"),
                        "definition": entry.get("definition", ""),
                    },
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    loaders = {
        "load-bearing": load_load_bearing,
        "claudeisms": load_archiewood,
        "claudisms": load_wespomeroy,
    }
    provenance = []
    grouped: dict[str, list[dict]] = defaultdict(list)
    raw_count = 0
    for name, spec in SOURCES.items():
        repo = args.source_root / name
        source_file = repo / spec["file"]
        records = loaders[name](repo)
        raw_count += len(records)
        source = {
            "repository": name,
            "url": spec["url"],
            "commit": commit(repo),
            "license": spec["license"],
            "license_file": spec["license_file"],
            "source_file": spec["file"],
            "source_sha256": sha256(source_file),
            "raw_record_count": len(records),
        }
        if spec["license_file"]:
            source["license_sha256"] = sha256(repo / spec["license_file"])
        provenance.append(source)
        for record in records:
            normalized = normalize(record["raw"])
            if not normalized:
                continue
            grouped[normalized].append(
                {
                    "repository": name,
                    "source_file": spec["file"],
                    **record,
                }
            )

    terms = [
        {
            "normalized": normalized,
            "raw_forms": sorted({item["raw"] for item in records}),
            "repository_categories": sorted(
                {item["source_category"] for item in records}
            ),
            "provenance": records,
        }
        for normalized, records in sorted(grouped.items())
    ]
    artifact = {
        "schema_version": 1,
        "purpose": "Contextual review of statistically or manually identified model-style wording",
        "policy": {
            "automatic_ban": False,
            "match_is_finding": True,
            "technical_term_requires_contextual_review": True,
            "paper_repetition_is_not_an_exemption": True,
        },
        "sources": provenance,
        "raw_record_count": raw_count,
        "normalized_term_count": len(terms),
        "duplicate_term_count": sum(len(term["provenance"]) > 1 for term in terms),
        "terms": terms,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(args.output),
        "sha256": sha256(args.output),
        "raw_record_count": raw_count,
        "normalized_term_count": len(terms),
        "duplicate_term_count": artifact["duplicate_term_count"],
        "source_commits": {item["repository"]: item["commit"] for item in provenance},
    }, sort_keys=True))


if __name__ == "__main__":
    main()
