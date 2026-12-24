#!/usr/bin/env python3
"""
Extract clean, complete-sentence prose paragraphs from research PDFs.

Why this exists: an earlier extraction pass leaked broken equation fragments,
list remnants, and truncated theorem statements into the corpus. This pass keeps
only paragraphs that read as ordinary running prose, labels each one with the
section it came from, and writes every rejected paragraph together with the rule
that rejected it so the decision is auditable.

Input: an inventory manifest produced by pdf_inventory.py.
Output: two JSON Lines files, one for accepted paragraphs and one for rejects,
plus a per-paper count table.

External tool used by bare name: pdftotext (poppler, on PATH). Default mode is
used on purpose. It reflows two column papers in reading order and repairs words
broken across a line, which the layout and raw modes do not.
"""

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

# Characters that signal mathematics rather than prose.
MATH_CHARS = set(
    "=+<>≤≥≈≠∼∝±×÷∗⋅∈∉⊂⊆∪∩∀∃∇∂∑∏∫√∞→←↔⇒⇐⇔⊕⊗†‡°µ"
    "αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΦΨΩ"
    "^_|~{}[]"
)

# Section headings we care about, mapped to coarse labels.
SECTION_MAP = [
    (r"^abstract\b", "abstract"),
    (r"^(\d+\.?\s+)?introduction\b", "introduction"),
    (r"^(\d+\.?\s+)?(related work|background|prior work|preliminaries)\b", "background"),
    (r"^(\d+\.?\s+)?(method|methods|methodology|approach|our approach|model|"
     r"algorithm|design|framework|problem (setup|setting|formulation))\b", "method"),
    (r"^(\d+\.?\s+)?(experiment|experiments|experimental setup|evaluation|setup)\b",
     "experiments"),
    (r"^(\d+\.?\s+)?(result|results|findings|analysis|main results)\b", "results"),
    (r"^(\d+\.?\s+)?(discussion|discussions)\b", "discussion"),
    (r"^(\d+\.?\s+)?(limitation|limitations|threats to validity|"
     r"broader impact|future work)\b", "limitations"),
    (r"^(\d+\.?\s+)?(conclusion|conclusions|concluding remarks|summary)\b", "conclusion"),
    (r"^(\d+\.?\s+)?(acknowledg)", "stop"),
    (r"^(\d+\.?\s+)?(references|bibliography)\b", "stop"),
    (r"^(\d+\.?\s+)?appendix\b", "stop"),
]
SECTION_RX = [(re.compile(p, re.I), lab) for p, lab in SECTION_MAP]

LIST_START = re.compile(r"^\s*([-•‣·*\u2022\u25aa\u25cf]|\(?[ivxlIVXL]+\)|\(?[a-zA-Z]\)|\d+[.)])\s+")
CAPTION = re.compile(r"^\s*(figure|fig\.|table|tab\.|algorithm|alg\.|listing|"
                     r"appendix|equation|eq\.)\s*\d", re.I)
THEOREM = re.compile(r"^\s*(theorem|lemma|proof|corollary|proposition|definition|"
                     r"assumption|remark|claim|condition|example|axiom)\b[\s.:0-9]", re.I)
URLISH = re.compile(r"https?://|www\.|\S+@\S+\.\S+|arxiv:\s*\d|doi:", re.I)
SENT_END = re.compile(r"[.!?][\"'\u201d\u2019)\]]*\s*$")
ABBREV_TAIL = re.compile(r"\b(e\.g|i\.e|et al|cf|vs|Fig|Eq|Tab|Sec|App|Ref|resp|"
                         r"approx|Dr|Prof|Mr|Ms|St|No|vol|pp)\.\s*$", re.I)
CITE_BRACKET = re.compile(r"\[[^\]]{1,60}\]")
INLINE_CITE = re.compile(r"\([A-Z][A-Za-z.'\- ]+ et al\.?,? \d{4}[a-z]?\)")
BAD_GLYPH = re.compile(r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f]")
MULTI_SPACE = re.compile(r"[ \t]+")

MIN_WORDS = 45
MAX_WORDS = 320
MIN_SENTENCES = 2
MAX_MATH_DENSITY = 0.035
MAX_DIGIT_DENSITY = 0.045
MIN_ALPHA_RATIO = 0.72
MAX_SHORT_TOKEN_RATIO = 0.14
MAX_CITE_PER_100W = 6.0


def run_pdftotext(path, timeout=180):
    try:
        p = subprocess.run(
            ["pdftotext", "-q", path, "-"],
            capture_output=True, timeout=timeout, check=False,
        )
        return p.returncode, p.stdout.decode("utf-8", "replace")
    except Exception as exc:  # noqa: BLE001
        return -1, f""


def strip_repeated_lines(pages):
    """Remove running headers and footers that repeat on many pages."""
    if len(pages) < 3:
        return pages
    counts = Counter()
    for pg in pages:
        lines = [ln.strip() for ln in pg.splitlines() if ln.strip()]
        for ln in lines[:3] + lines[-3:]:
            if 3 <= len(ln) <= 130:
                counts[ln] += 1
    threshold = max(3, int(0.5 * len(pages)))
    repeated = {ln for ln, c in counts.items() if c >= threshold}
    out = []
    for pg in pages:
        keep = [ln for ln in pg.splitlines() if ln.strip() not in repeated]
        out.append("\n".join(keep))
    return out


def is_heading(line):
    s = line.strip()
    if not s or len(s) > 90:
        return None
    for rx, lab in SECTION_RX:
        if rx.match(s):
            return lab
    return None


def looks_like_page_number(line):
    s = line.strip()
    return bool(re.fullmatch(r"[\divxlcIVXLC]{1,6}", s))


def reflow_paragraphs(numbered_lines, typical_width):
    """
    Join wrapped lines back into paragraphs.

    pdftotext default mode emits one physical line per rendered line. Inside a
    paragraph the non final lines run close to the full column width. A short
    line therefore suggests a paragraph end, but only when the text so far
    already ends a sentence and the next line starts a new one. Breaking on
    short lines alone shatters every paragraph that happens to contain an
    inline formula, which is what produced the earlier truncated fragments.
    """
    raw = [ln for _, ln in numbered_lines]
    pages_of = [pg for pg, _ in numbered_lines]
    cut = max(30, 0.80 * typical_width)

    paras, buf, buf_pages = [], [], []

    def flush():
        if buf:
            parts = [x.strip() for x in buf if x.strip()]
            joined = ""
            for k, part in enumerate(parts):
                if k == 0:
                    joined = part
                    continue
                if joined.endswith("-") and part[:1].islower():
                    joined = joined[:-1] + part
                else:
                    joined = joined + " " + part
            if joined:
                paras.append((buf_pages[0], joined))
            buf.clear()
            buf_pages.clear()

    def buf_ends_sentence():
        if not buf:
            return False
        tail = buf[-1].strip()
        return bool(SENT_END.search(tail)) and not ABBREV_TAIL.search(tail)

    n = len(raw)
    for i, ln in enumerate(raw):
        s = ln.strip()
        if not s or looks_like_page_number(s):
            flush()
            continue
        if is_heading(s) is not None:
            flush()
            paras.append(("__HEADING__", s))
            continue
        if LIST_START.match(s) or CAPTION.match(s) or THEOREM.match(s):
            flush()
            buf.append(s)
            buf_pages.append(pages_of[i])
            flush()
            continue
        buf.append(s)
        buf_pages.append(pages_of[i])
        # Decide whether this line closes the paragraph.
        nxt = ""
        for j in range(i + 1, min(i + 3, n)):
            if raw[j].strip():
                nxt = raw[j].strip()
                break
        if not nxt:
            flush()
            continue
        starts_new = bool(re.match(r"[\"'(\[]?[A-Z]", nxt))
        if len(ln) < cut and buf_ends_sentence() and starts_new:
            flush()
    flush()
    return paras


def document_line_width(pages):
    """Typical full column line width over the whole document."""
    lens = []
    for pg in pages:
        for ln in pg.split("\n"):
            L = len(ln.rstrip())
            if L > 25:
                lens.append(L)
    if not lens:
        return 80.0
    lens.sort()
    # Use a high percentile so inline formulas and short lines do not drag the
    # estimate down the way a median does.
    return float(lens[int(0.75 * (len(lens) - 1))])


def clean_text(t):
    t = t.replace("\u00ad", "")
    t = t.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("ﬀ", "ff")
    t = t.replace("ﬃ", "ffi").replace("ﬄ", "ffl")
    t = t.replace("\u2019", "'").replace("\u2018", "'")
    t = t.replace("\u201c", '"').replace("\u201d", '"')
    t = MULTI_SPACE.sub(" ", t).strip()
    return t


def sentence_split(t):
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z(\"'])", t)
    return [p for p in parts if p.strip()]


def gate(text):
    """Return a list of failure reasons. Empty list means the paragraph passes."""
    bad = []
    if BAD_GLYPH.search(text):
        bad.append("bad_glyph")
    words = text.split()
    n = len(words)
    if n < MIN_WORDS:
        bad.append("too_short")
    if n > MAX_WORDS:
        bad.append("too_long")
    if not re.match(r"[\"\'(\[]?[A-Z]", text):
        bad.append("no_capital_start")
    if re.match(r"^[A-Za-z]?\d{2,4}[a-z]?\s*[)\]],", text):
        bad.append("opens_with_citation_fragment")
    if not SENT_END.search(text) or ABBREV_TAIL.search(text):
        bad.append("truncated_no_terminal_punct")
    if LIST_START.match(text):
        bad.append("list_item")
    if CAPTION.match(text):
        bad.append("caption")
    if THEOREM.match(text):
        bad.append("theorem_block")
    if URLISH.search(text):
        bad.append("url_or_email_or_id")

    total = max(1, len(text))
    math_density = sum(ch in MATH_CHARS for ch in text) / total
    if math_density > MAX_MATH_DENSITY:
        bad.append(f"math_density_{math_density:.3f}")
    digit_density = sum(ch.isdigit() for ch in text) / total
    if digit_density > MAX_DIGIT_DENSITY:
        bad.append(f"digit_density_{digit_density:.3f}")
    alpha_ratio = sum(ch.isalpha() or ch.isspace() for ch in text) / total
    if alpha_ratio < MIN_ALPHA_RATIO:
        bad.append(f"low_alpha_{alpha_ratio:.2f}")

    # Stray single letters and symbol runs are the fingerprint of a mangled
    # equation that survived line reflow.
    short_tokens = sum(1 for w in words if len(w.strip(".,;:()[]")) <= 1)
    if n and short_tokens / n > MAX_SHORT_TOKEN_RATIO:
        bad.append("many_single_char_tokens")

    sents = sentence_split(text)
    if len(sents) < MIN_SENTENCES:
        bad.append("single_sentence")
    if sents and max(len(s.split()) for s in sents) > 130:
        bad.append("runaway_sentence")

    ncite = len(CITE_BRACKET.findall(text)) + len(INLINE_CITE.findall(text))
    if n and (100.0 * ncite / n) > MAX_CITE_PER_100W:
        bad.append("citation_dense")

    if re.search(r"\b(Copyright|All rights reserved|Preprint|Under review|"
                 r"Submitted to|Accepted at)\b", text, re.I):
        bad.append("front_matter")
    if text.isupper():
        bad.append("all_caps")
    return bad


def process_pdf(rec):
    path = rec["path"]
    paper_id = rec["paper_id"]
    rc, txt = run_pdftotext(path)
    if rc != 0 or len(txt.strip()) < 500:
        return paper_id, [], [], {"paper_id": paper_id, "error": "extract_failed"}

    pages = txt.split("\f")
    pages = strip_repeated_lines(pages)
    typical_width = document_line_width(pages)

    numbered = []
    for pno, pg in enumerate(pages, start=1):
        for ln in pg.split("\n"):
            numbered.append((pno, ln.rstrip()))

    accepted, rejected = [], []
    section = "front"
    idx = 0
    for pno, item in reflow_paragraphs(numbered, typical_width):
        if pno == "__HEADING__":
            lab = is_heading(item)
            if lab == "stop":
                break
            if lab:
                section = lab
            continue
        text = clean_text(item)
        if not text:
            continue
        idx += 1
        reasons = gate(text)
        row = {
            "paper_id": paper_id,
            "para_index": idx,
            "page": pno,
            "section": section,
            "words": len(text.split()),
            "text": text,
            "source_pdf": path,
            "source_sha256": rec["sha256"],
            "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        }
        if reasons:
            row["reject_reasons"] = reasons
            rejected.append(row)
        else:
            accepted.append(row)

    counts = {
        "paper_id": paper_id,
        "source_pdf": path,
        "pages": rec.get("pages"),
        "paragraphs_seen": idx,
        "accepted": len(accepted),
        "rejected": len(rejected),
        "sections_accepted": dict(Counter(a["section"] for a in accepted)),
    }
    return paper_id, accepted, rejected, counts


def make_paper_id(path, sha):
    base = os.path.splitext(os.path.basename(path))[0]
    base = re.sub(r"[^A-Za-z0-9]+", "_", base).strip("_").lower()[:60]
    return f"{base or 'paper'}__{sha[:8]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    inv = json.load(open(args.inventory))
    cands = [
        r for r in inv["records"]
        if r.get("is_canonical")
        and not r.get("excluded_by_path")
        and r.get("text_ok")
        and r.get("doc_class") in ("paper", "paper_like")
        and r.get("sha256")
    ]
    for r in cands:
        r["paper_id"] = make_paper_id(r["path"], r["sha256"])
    if args.limit:
        cands = cands[: args.limit]

    os.makedirs(args.outdir, exist_ok=True)
    t0 = time.time()
    all_acc, all_rej, all_counts = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, (pid, acc, rej, cnt) in enumerate(ex.map(process_pdf, cands)):
            all_acc.extend(acc)
            all_rej.extend(rej)
            all_counts.append(cnt)
            if (i + 1) % 25 == 0:
                sys.stderr.write(f"  {i+1}/{len(cands)} papers\n")

    # Drop paragraphs that repeat verbatim across papers, which are boilerplate.
    seen = {}
    dedup_acc = []
    dropped_dup = 0
    for a in all_acc:
        k = a["text_sha256"]
        if k in seen:
            dropped_dup += 1
            continue
        seen[k] = a["paper_id"]
        dedup_acc.append(a)

    with open(os.path.join(args.outdir, "passages.jsonl"), "w") as fh:
        for a in dedup_acc:
            fh.write(json.dumps(a) + "\n")
    with open(os.path.join(args.outdir, "rejected.jsonl"), "w") as fh:
        for r in all_rej:
            fh.write(json.dumps(r) + "\n")
    with open(os.path.join(args.outdir, "per_paper_counts.json"), "w") as fh:
        json.dump(all_counts, fh, indent=1)

    reason_counter = Counter()
    for r in all_rej:
        for reason in r["reject_reasons"]:
            reason_counter[re.sub(r"_[0-9.]+$", "", reason)] += 1

    manifest = {
        "created_utc": time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()),
        "host": os.uname().nodename,
        "inventory": args.inventory,
        "papers_considered": len(cands),
        "papers_with_any_accepted": sum(1 for c in all_counts if c.get("accepted")),
        "paragraphs_seen": sum(c.get("paragraphs_seen", 0) for c in all_counts),
        "accepted_before_crosspaper_dedup": len(all_acc),
        "accepted": len(dedup_acc),
        "dropped_cross_paper_duplicates": dropped_dup,
        "rejected": len(all_rej),
        "reject_reason_counts": dict(reason_counter.most_common()),
        "section_counts": dict(Counter(a["section"] for a in dedup_acc)),
        "gates": {
            "min_words": MIN_WORDS, "max_words": MAX_WORDS,
            "min_sentences": MIN_SENTENCES,
            "max_math_density": MAX_MATH_DENSITY,
            "max_digit_density": MAX_DIGIT_DENSITY,
            "min_alpha_ratio": MIN_ALPHA_RATIO,
            "max_short_token_ratio": MAX_SHORT_TOKEN_RATIO,
            "max_citations_per_100_words": MAX_CITE_PER_100W,
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.outdir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
