#!/usr/bin/env python3
"""Retrieve hash-bound human paragraphs from a named reference collection."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import re
import sqlite3
from pathlib import Path

ROLE_TERMS = {
    "evaluation": "evaluation experiment benchmark episode run seed task goal baseline average variance standard error",
    "methods": "method procedure algorithm training implementation setting parameter model",
    "results": "result results improve outperform comparison difference average variance observation",
    "comparison": "compare comparison baseline whereas while however contrast difference",
    "clarification": "means defined namely specifically refers relation because therefore",
    "limitation": "limitation however although may only condition assumption failure",
    "contribution": "we propose we present we introduce contribution method problem",
    "argument": "because therefore however thus evidence result suggests shows",
}
STOP = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "we", "with",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def terms(text: str) -> list[str]:
    found = [x.lower() for x in re.findall(r"[A-Za-z][A-Za-z0-9-]{1,}", text)]
    return list(dict.fromkeys(x for x in found if x not in STOP))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--index-sha256", required=True)
    parser.add_argument("--collection", choices=("pre2023", "carlini", "user", "all"), required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--role", choices=sorted(ROLE_TERMS), required=True)
    parser.add_argument("--field", action="append", default=[])
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    index_hash = sha256(args.index)
    if index_hash != args.index_sha256:
        raise SystemExit(f"index hash mismatch: {index_hash}")
    query_terms = terms(args.query)
    if not query_terms:
        raise SystemExit("query has no searchable terms")
    role_terms = terms(ROLE_TERMS[args.role])
    expression = " OR ".join(f'"{term}"' for term in query_terms[:40])
    limit = min(max(args.limit, 1), 20)

    connection = sqlite3.connect(args.index.resolve().as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        sql = """
            SELECT p.row_id,p.collection,p.source_line,p.paragraph_index,p.doc_id,p.era,p.field,
                   p.text,p.text_sha256,bm25(paragraphs_fts) AS rank
            FROM paragraphs_fts JOIN paragraphs p ON p.row_id=paragraphs_fts.rowid
            WHERE paragraphs_fts MATCH ?
        """
        params: list[object] = [expression]
        if args.collection != "all":
            sql += " AND p.collection = ?"
            params.append(args.collection)
        if args.field:
            sql += " AND p.field IN (" + ",".join("?" for _ in args.field) + ")"
            params.extend(args.field)
        sql += " ORDER BY rank,p.collection,p.doc_id,p.row_id LIMIT ?"
        params.append(max(300, limit * 40))
        candidates = [dict(row) for row in connection.execute(sql, params)]
        bigrams = [" ".join(query_terms[i : i + 2]) for i in range(len(query_terms) - 1)]
        for candidate in candidates:
            low = candidate["text"].lower()
            word_hit = lambda term: bool(re.search(r"(?<![a-z])" + re.escape(term) + r"(?![a-z])", low))
            candidate["query_term_hits"] = sum(word_hit(term) for term in query_terms)
            candidate["role_term_hits"] = sum(word_hit(term) for term in role_terms)
            candidate["query_bigram_hits"] = sum(phrase in low for phrase in bigrams)
            candidate["retrieval_score"] = (
                10 * candidate["query_term_hits"]
                + 5 * candidate["query_bigram_hits"]
                + candidate["role_term_hits"]
            )
        candidates.sort(
            key=lambda row: (
                -row["retrieval_score"], row["rank"], row["collection"], row["doc_id"], row["row_id"]
            )
        )
        results = []
        for position, row in enumerate(candidates[:limit], 1):
            neighbors = [
                dict(item)
                for item in connection.execute(
                    """
                    SELECT collection,row_id,paragraph_index,doc_id,era,field,text,text_sha256
                    FROM paragraphs
                    WHERE collection=? AND doc_id=? AND paragraph_index BETWEEN ? AND ? AND paragraph_index != ?
                    ORDER BY paragraph_index
                    """,
                    (row["collection"], row["doc_id"], row["paragraph_index"] - 1, row["paragraph_index"] + 1, row["paragraph_index"]),
                )
            ]
            results.append(
                {
                    "evidence_id": f"retrieval:{args.output.stem}:{position}",
                    **{key: row[key] for key in (
                        "collection", "row_id", "source_line", "paragraph_index", "doc_id", "era", "field",
                        "text", "text_sha256", "rank", "retrieval_score", "query_term_hits",
                        "role_term_hits", "query_bigram_hits",
                    )},
                    "neighboring_paragraphs": neighbors,
                }
            )
        metadata = dict(connection.execute("SELECT key,value FROM metadata"))
    finally:
        connection.close()

    record = {
        "schema_version": 2,
        "retrieved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "query": args.query,
        "role": args.role,
        "collection_filter": args.collection,
        "field_filter": args.field,
        "fts_expression": expression,
        "index_path": str(args.index.resolve()),
        "index_sha256": index_hash,
        "retrieval_tool_sha256": sha256(Path(__file__).resolve()),
        "corpus_metadata": metadata,
        "result_count": len(results),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "results": len(results), "collection": args.collection}, sort_keys=True))
    return 0 if results else 3


if __name__ == "__main__":
    raise SystemExit(main())
