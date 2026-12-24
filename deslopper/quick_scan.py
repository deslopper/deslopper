#!/usr/bin/env python3
"""Zero-dependency quick scan for academic response residue and self-sabotage cues.

This tool diagnoses text. It does not rewrite or prove machine authorship.
"""

import argparse
import csv
import json
import re
from pathlib import Path

CAVEATS = [
    (r"\bit is worth noting\b", "it is worth noting"),
    (r"\bwe acknowledge\b", "we acknowledge"),
    (r"\badmittedly\b", "admittedly"),
    (r"\bto be fair\b", "to be fair"),
    (r"\bimportant (?:limitation|caveat)\b", "important limitation/caveat"),
    (r"\bsignificant (?:limitation|caveat)\b", "significant limitation/caveat"),
    (r"\bone caveat\b", "one caveat"),
    (r"\bthat said\b", "that said"),
    (r"\bwe cannot (?:rule out|exclude)\b", "we cannot rule out/exclude"),
    (r"\bit is possible that\b", "it is possible that"),
    (r"\bmay be due to\b", "may be due to"),
    (r"\bcould be explained by\b", "could be explained by"),
    (r"\bwe were unable to\b", "we were unable to"),
]
HEDGES = [
    r"\bmay\b", r"\bmight\b", r"\bcould\b", r"\bpossibly\b", r"\bperhaps\b",
    r"\bpotentially\b", r"\bsuggests?\b", r"\bappears? to\b", r"\bseems? to\b",
    r"\btends? to\b", r"\bsomewhat\b", r"\brelatively\b", r"\bpresumably\b",
    r"\barguably\b", r"\bto some extent\b", r"\bin principle\b", r"\bin some cases\b",
]
UNDERCUT = [
    (r"\bwe (?:make no|do not|don't) claim\b", "we make/do not claim"),
    (r"\bmerely\b", "merely"),
    (r"\bnothing more than\b", "nothing more than"),
    (r"\bonly a (?:first|preliminary|partial)\b", "only a first/preliminary/partial"),
    (r"\ba first step\b", "a first step"),
    (r"\bproof of concept\b", "proof of concept"),
    (r"\bshould not be (?:taken|read|interpreted) as\b", "should not be taken/read/interpreted as"),
    (r"\bdoes not constitute\b", "does not constitute"),
    (r"\bfalls short of\b", "falls short of"),
    (r"\bwe stop short of\b", "we stop short of"),
    (r"\bpreliminary\b", "preliminary"),
]
DEFEAT = [
    (r"\bthe main result weakened\b", "the main result weakened"),
    (r"\bthe positive result did not replicate\b", "the positive result did not replicate"),
    (r"\ba real loss of significance\b", "a real loss of significance"),
    (r"\bonly\s+(?:\w+|\d+)\s+seeds? (?:were|was) positive\b", "only X seeds were positive"),
    (r"\bsuperiority was not established\b", "superiority was not established"),
    (r"\bfailed to establish superiority\b", "failed to establish superiority"),
    (r"\bdid not achieve (?:statistical )?significance\b", "did not achieve significance"),
]
RIVAL = [
    (r"\bit is possible that\b", "it is possible that"),
    (r"\bmay be due to\b", "may be due to"),
    (r"\bcould be explained by\b", "could be explained by"),
    (r"\bwe cannot (?:rule out|exclude)\b", "we cannot rule out/exclude"),
    (r"\ban alternative explanation\b", "an alternative explanation"),
    (r"\bmight instead\b", "might instead"),
]
ANSWER = re.compile(
    r"\b(?:we rule (?:this|it) out|we control for|the control|we test(?:ed)? this|"
    r"to check this|this is excluded by|we address this|inconsistent with)\b", re.I
)
SCAFFOLD = re.compile(
    r"(?im)^\s*(?:#{1,6}\s*)?(?:here(?:'s| is)|below is|revised|rewritten|alternative "
    r"version|reworded version|rephrased version|translation|text|rewrite)\b[^.!?\n]{0,80}:?\s*$"
)
HOUSE_CHARS = {
    "\\u2014": "long dash U+2014",
    "\\u2013": "long dash U+2013",
    "\\u201c": "curly double quote",
    "\\u201d": "curly double quote",
    "\\u2018": "curly single quote",
    "\\u2019": "curly single quote",
}


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n\s*\n", text) if s.strip()]


def add(findings, category, pattern, span, severity, note):
    findings.append({"category": category, "pattern": pattern, "span": span,
                     "severity": severity, "note": note})


def load_reference(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return {row["word"]: row for row in csv.DictReader(fh)}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Quick academic deslop scan")
    parser.add_argument("text", help="UTF-8 plain-text or Markdown file")
    parser.add_argument("--section", default="unknown",
                        choices=["abstract", "introduction", "related_work", "method",
                                 "results", "discussion", "limitations", "conclusion", "unknown"])
    parser.add_argument("--reference", help="academic word reference CSV (default: the bundled table)")
    parser.add_argument("--rare-words", action="store_true",
                        help="also list words used in at most --max-academic-papers")
    parser.add_argument("--max-academic-papers", type=int, default=1)
    parser.add_argument("--rare-limit", type=int, default=80)
    parser.add_argument("--json", dest="json_path")
    parser.add_argument("--no-overflag", action="store_true",
                        help="do not flag the maintainer over-flag terms in data/user_overflag_terms.txt")
    args = parser.parse_args(argv)

    text = Path(args.text).read_text(encoding="utf-8", errors="replace")
    sents = sentences(text)
    findings = []

    for match in SCAFFOLD.finditer(text):
        add(findings, "response residue", "assistant wrapper", match.group(0).strip(),
            "HIGH", "Remove the response label, not the paper content.")

    for escaped, label in HOUSE_CHARS.items():
        char = escaped.encode("ascii").decode("unicode_escape")
        count = text.count(char)
        if count:
            add(findings, "house style", label, f"{count} occurrence(s)", "REVIEW",
                "Replace according to grammatical function; presence alone does not prove authorship.")

    caveat_home = args.section in {"discussion", "limitations"}
    for pattern, label in CAVEATS:
        for match in re.finditer(pattern, text, re.I):
            severity = "REVIEW" if caveat_home else ("HIGH" if args.section in {"abstract", "results"} else "MEDIUM")
            add(findings, "caveat placement", label, match.group(0), severity,
                "Keep necessary scope, but place and state it once.")

    hedge_re = re.compile("|".join(HEDGES), re.I)
    for sent in sents:
        hits = [m.group(0) for m in hedge_re.finditer(sent)]
        if len(hits) >= 2:
            add(findings, "stacked hedging", ", ".join(hits), sent[:300], "MEDIUM",
                "Retain the one qualification required by the evidence.")

    if args.section != "limitations":
        for pattern, label in UNDERCUT:
            for match in re.finditer(pattern, text, re.I):
                severity = "REVIEW" if label == "preliminary" else "MEDIUM"
                add(findings, "contribution undercutting", label, match.group(0), severity,
                    "State what the work establishes, then give its exact boundary.")

    for pattern, label in DEFEAT:
        for match in re.finditer(pattern, text, re.I):
            add(findings, "secondary criterion framed as defeat", label, match.group(0), "MEDIUM",
                "Lead with the primary result; preserve the narrower null comparison separately.")

    for index, sent in enumerate(sents):
        following = sents[index + 1] if index + 1 < len(sents) else ""
        for pattern, label in RIVAL:
            if re.search(pattern, sent, re.I) and not ANSWER.search(sent + " " + following):
                add(findings, "unanswered rival explanation", label, sent[:300], "MEDIUM",
                    "Answer with an existing control or move the unresolved point to limitations.")

    overflag_path = Path(__file__).resolve().parent / "data" / "user_overflag_terms.txt"
    if not args.no_overflag and overflag_path.is_file():
        terms = [t.strip() for t in overflag_path.read_text(encoding="utf-8").splitlines()
                 if t.strip() and not t.startswith("#")]
        for term in terms:
            for match in re.finditer(r"\b%s\b" % re.escape(term), text, re.I):
                add(findings, "maintainer over-flag term", term, match.group(0), "REVIEW",
                    "Flagged by a maintainer's over-flag preference. Ask the author; never replace automatically.")

    rare = []
    if args.rare_words:
        if not args.reference:
            matches = sorted((Path(__file__).resolve().parent / "data").glob("academic_word_reference_*.csv"))
            if len(matches) != 1:
                raise SystemExit("--rare-words requires --reference.")
            args.reference = str(matches[0])
        rows = load_reference(args.reference)
        seen = sorted(set(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text.lower())))
        for word in seen:
            row = rows.get(word)
            papers = int(row["academic_papers"]) if row else 0
            if papers <= args.max_academic_papers:
                rare.append({"word": word, "academic_papers": papers,
                             "academic_count": int(row["academic_count"]) if row else 0})
        rare = rare[:args.rare_limit]

    report = {"file": str(Path(args.text)), "section": args.section,
              "findings": findings, "rare_word_review": rare,
              "limits": [
                  "This is a literal quick scan, not proof of machine authorship.",
                  "Rare words require contextual review and must not be replaced automatically.",
                  "The scanner does not verify scientific correctness or rewrite text."
              ]}
    if args.json_path:
        Path(args.json_path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Findings: {len(findings)}")
    for i, item in enumerate(findings, 1):
        print(f"{i}. [{item['severity']}] {item['category']}: {item['pattern']}")
        print(f"   span: {item['span']}")
        print(f"   action: {item['note']}")
    if args.rare_words:
        print(f"Rare or absent word review: {len(rare)} shown")
        for item in rare:
            print(f"  {item['word']}: {item['academic_count']} use(s) in {item['academic_papers']} paper(s)")


if __name__ == "__main__":
    main()
