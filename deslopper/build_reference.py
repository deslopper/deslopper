#!/usr/bin/env python3
"""Build an all-word academic frequency reference.

The primary output answers how often an exact word form occurs in a broad academic
corpus. An optional older-paper manifest adds a stricter pre-2022 pilot column. 

TF-IDF is document-relative. This builder therefore stores the reusable academic
inverse-document-frequency part, plus the more interpretable raw count, rate per
million words, and number and share of papers using each word.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone

TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
FENCE_RE = re.compile(r"```.*?```", re.S)
INLINE_CODE_RE = re.compile(r"`[^`]*`")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
PATH_RE = re.compile(r"(?:/[A-Za-z0-9_.-]+){2,}")
LATEX_RE = re.compile(r"\\[A-Za-z]+(?:\*|\{[^{}]*\})?")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tokens(text, clean_markup=False):
    text = (text or "").replace("\u2018", "'").replace("\u2019", "'")
    if clean_markup:
        text = FENCE_RE.sub(" ", text)
        text = INLINE_CODE_RE.sub(" ", text)
        text = URL_RE.sub(" ", text)
        text = PATH_RE.sub(" ", text)
        text = LATEX_RE.sub(" ", text)
    return [m.group(0).lower() for m in TOKEN_RE.finditer(text)]


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def count_documents(records, text_field, doc_key, clean_markup=False, section_field=None):
    counts = Counter()
    documents = defaultdict(set)
    sections = defaultdict(Counter)
    all_docs = set()
    total_tokens = 0
    rows = 0
    for rec in records:
        rows += 1
        key = tuple(rec.get(k) for k in doc_key)
        all_docs.add(key)
        section = str(rec.get(section_field, "unknown") or "unknown") if section_field else "unknown"
        seen = set()
        for word in tokens(rec.get(text_field, ""), clean_markup=clean_markup):
            counts[word] += 1
            sections[word][section] += 1
            seen.add(word)
            total_tokens += 1
        for word in seen:
            documents[word].add(key)
    return {
        "counts": counts,
        "documents": documents,
        "sections": sections,
        "all_docs": all_docs,
        "tokens": total_tokens,
        "rows": rows,
    }


def academic_status(document_count):
    if document_count >= 5:
        return "established_academic_use"
    if document_count >= 2:
        return "attested_academic_use"
    if document_count == 1:
        return "rare_academic_use"
    return "absent_from_reference"


def top_sections(counter, limit=4):
    return ";".join(f"{name}:{count}" for name, count in counter.most_common(limit))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build an all-word academic frequency reference")
    ap.add_argument("--academic", required=True, help="JSONL with academic text")
    ap.add_argument("--academic-text-field", default="text")
    ap.add_argument("--academic-doc-key", default="paper_id")
    ap.add_argument("--academic-section-field", default="section")
    ap.add_argument("--older-manifest", help="optional JSONL whose paper_id values define an older pilot")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)

    if os.path.exists(args.out_dir):
        raise SystemExit(f"refusing to overwrite existing directory: {args.out_dir}")
    os.makedirs(args.out_dir)

    academic_rows = list(load_jsonl(args.academic))
    academic = count_documents(
        academic_rows,
        args.academic_text_field,
        tuple(args.academic_doc_key.split(",")),
        clean_markup=False,
        section_field=args.academic_section_field,
    )

    older_ids = set()
    older = {"counts": Counter(), "documents": defaultdict(set), "sections": defaultdict(Counter),
             "all_docs": set(), "tokens": 0, "rows": 0}
    if args.older_manifest:
        older_ids = {r.get("paper_id") for r in load_jsonl(args.older_manifest)}
        older_rows = [r for r in academic_rows if r.get("paper_id") in older_ids]
        older = count_documents(
            older_rows,
            args.academic_text_field,
            tuple(args.academic_doc_key.split(",")),
            clean_markup=False,
            section_field=args.academic_section_field,
        )

    academic_docs_total = len(academic["all_docs"])
    older_docs_total = len(older["all_docs"])
    vocabulary = sorted(academic["counts"])

    columns = [
        "word", "academic_status", "academic_count", "academic_papers",
        "academic_paper_pct", "academic_per_million", "academic_idf",
        "academic_top_sections", "older_pilot_count", "older_pilot_papers",
        "older_pilot_paper_pct", "older_pilot_per_million",
    ]
    output_path = os.path.join(args.out_dir, "academic_word_reference.csv")
    rows_out = []
    for word in vocabulary:
        ac = academic["counts"].get(word, 0)
        ad = len(academic["documents"].get(word, ()))
        oc = older["counts"].get(word, 0)
        od = len(older["documents"].get(word, ()))
        arate = 1_000_000.0 * ac / max(1, academic["tokens"])
        orate = 1_000_000.0 * oc / max(1, older["tokens"])
        row = {
            "word": word,
            "academic_status": academic_status(ad),
            "academic_count": ac,
            "academic_papers": ad,
            "academic_paper_pct": round(100.0 * ad / max(1, academic_docs_total), 4),
            "academic_per_million": round(arate, 4),
            "academic_idf": round(math.log((academic_docs_total + 1) / (ad + 1)) + 1.0, 6),
            "academic_top_sections": top_sections(academic["sections"].get(word, Counter())),
            "older_pilot_count": oc,
            "older_pilot_papers": od,
            "older_pilot_paper_pct": round(100.0 * od / max(1, older_docs_total), 4),
            "older_pilot_per_million": round(orate, 4),
        }
        rows_out.append(row)

    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows_out)

    metadata = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "method": {
            "tokenization": "lowercased exact alphabetic surface forms with internal apostrophes",
            "academic_idf": "natural log((number of papers + 1)/(papers containing word + 1)) + 1",
            "status_thresholds": {
                "established_academic_use": "at least 5 papers",
                "attested_academic_use": "2 to 4 papers",
                "rare_academic_use": "1 paper",
                "absent_from_reference": "0 papers",
            },
        },
        "academic": {
            "path": args.academic,
            "sha256": sha256(args.academic),
            "rows": academic["rows"],
            "papers": academic_docs_total,
            "tokens": academic["tokens"],
        },
        "older_pilot": {
            "manifest": args.older_manifest,
            "manifest_sha256": sha256(args.older_manifest) if args.older_manifest else None,
            "manifest_papers": len(older_ids),
            "matched_papers": older_docs_total,
            "rows": older["rows"],
            "tokens": older["tokens"],
            "boundary": "high or medium confidence pre-2022 pilot, not the complete 60-paper pre-2022 census",
        },
        "vocabulary_rows": len(rows_out),
        "output": output_path,
    }
    with open(os.path.join(args.out_dir, "metadata.json"), "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    with open(os.path.join(args.out_dir, "SHA256SUMS"), "w", encoding="utf-8") as fh:
        for name in ("academic_word_reference.csv", "metadata.json"):
            fh.write(f"{sha256(os.path.join(args.out_dir, name))}  {name}\n")

    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
