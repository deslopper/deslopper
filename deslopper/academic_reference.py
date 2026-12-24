#!/usr/bin/env python3
"""Look up exact words in the bundled academic-only frequency and IDF table."""

import argparse
import csv
import re
from pathlib import Path


def find_reference(script_dir):
    matches = sorted(script_dir.glob("academic_word_reference_*.csv"))
    if len(matches) != 1:
        raise SystemExit("Pass --reference because exactly one bundled reference was not found.")
    return matches[0]


def load_rows(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return {row["word"]: row for row in csv.DictReader(fh)}


def forms_for(base):
    forms = {base, base + "s", base + "ed", base + "ing"}
    if base.endswith("y") and len(base) > 1 and base[-2] not in "aeiou":
        forms.update({base[:-1] + "ies", base[:-1] + "ied"})
    if base.endswith("e"):
        forms.add(base[:-1] + "ing")
    return sorted(forms)


def print_row(word, row):
    print(word)
    if row is None:
        print("  academic use: absent from this filtered reference")
        print("  interpretation: review context; absence is not proof of non-academic use")
        return
    print(f"  status: {row['academic_status']}")
    print(f"  count: {row['academic_count']} in {row['academic_papers']} papers")
    print(f"  paper share: {row['academic_paper_pct']} percent")
    print(f"  uses per million: {row['academic_per_million']}")
    print(f"  academic IDF: {row['academic_idf']}")
    print(f"  older pilot: {row['older_pilot_count']} uses in {row['older_pilot_papers']} papers")
    if row.get("academic_top_sections"):
        print(f"  sections: {row['academic_top_sections']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Academic word frequency and IDF lookup")
    parser.add_argument("words", nargs="*", help="exact words to look up")
    parser.add_argument("--reference", help="bundled academic_word_reference CSV")
    parser.add_argument("--family", help="look up a base word and common inflections")
    parser.add_argument("--text", help="scan a UTF-8 text file for rare or absent words")
    parser.add_argument("--max-academic-papers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args(argv)

    script_dir = Path(__file__).resolve().parent / "data"
    reference = Path(args.reference) if args.reference else find_reference(script_dir)
    rows = load_rows(reference)
    requested = [w.lower() for w in args.words]
    if args.family:
        requested.extend(forms_for(args.family.lower()))
    if args.text:
        text = Path(args.text).read_text(encoding="utf-8", errors="replace")
        words = sorted(set(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text.lower())))
        requested.extend(
            word for word in words
            if int(rows.get(word, {}).get("academic_papers", 0)) <= args.max_academic_papers
        )
    if not requested:
        parser.error("Give words, --family, or --text.")

    emitted = set()
    count = 0
    for word in requested:
        if word in emitted:
            continue
        emitted.add(word)
        print_row(word, rows.get(word))
        count += 1
        if count >= args.limit:
            print(f"Stopped at --limit {args.limit}.")
            break


if __name__ == "__main__":
    main()
