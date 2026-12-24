#!/usr/bin/env python3
"""Body-prose extraction for LaTeX and Markdown. Standard library only.

Carried over from tools/paper-deslop/deslop_check.py with the two extraction fixes
already applied (paragraph line unwrapping, and recursive \\input splicing), then
extended for v2:

  - captions, footnotes and abstract can be isolated or excluded by name
  - the per-section splitter reports the sectioning depth
  - math, citations, code and inline verbatim map to stable placeholder words so a
    parser sees a grammatical sentence instead of a broken one
  - protected spans are recorded with their character offsets so a later pass can
    verify them exactly

v1 is not modified. This is a copy plus additions.
"""

import os
import re

MATH_TOKEN = "Mathexpr"
CITE_TOKEN = "Citeref"
CODE_TOKEN = "Codeitem"
REF_TOKEN = "Crossref"

LATEX_DROP_ENVS = [
    "equation", "equation*", "align", "align*", "gather", "gather*", "eqnarray",
    "eqnarray*", "multline", "multline*", "array", "matrix", "bmatrix", "pmatrix",
    "cases", "split", "figure", "figure*", "table", "table*", "tabular", "tabularx",
    "longtable", "lstlisting", "verbatim", "Verbatim", "minted", "algorithm",
    "algorithmic", "algorithm2e", "thebibliography", "tikzpicture", "wrapfigure",
    "subfigure", "wraptable", "sidewaystable", "supplementary",
]

# Spans that must survive an edit unchanged. Recorded, never rewritten.
PROTECTED_PATTERNS = [
    ("number", r"(?<![\w.])\d+(?:[.,]\d+)*\s*(?:%|percent|x|ms|s|GB|MB|KB|MiB|GiB|"
               r"TB|Hz|GHz|MHz|K|B|bit|bits|byte|bytes|W|kW|USD)?(?![\w.])"),
    ("citation", r"\\(?:cite|citep|citet|citeauthor|citeyear|parencite|textcite)"
                 r"\*?(?:\[[^\]]*\])*\{[^}]*\}"),
    ("url", r"https?://\S+|doi:\S+|10\.\d{4,}/\S+"),
    ("path", r"(?:/[\w.\-]+){2,}/?"),
    ("quotation", r"``[^']{2,200}''|\"[^\"]{6,200}\""),
    ("math", r"(?<!\\)\$[^$]{1,400}?(?<!\\)\$"),
    ("identifier", r"\b(?:[a-z]+_[a-z_0-9]+|[A-Za-z]+\d[\w-]*|[A-Z]{2,}(?:-[A-Z0-9]+)?)\b"),
]


def unwrap_lines(text):
    """Join hard-wrapped lines inside a paragraph, keep blank lines as breaks.

    A parser and the sentence splitter both treat a newline as meaningful. LaTeX and
    Markdown sources wrap at a fixed column, so without this every wrapped line reads
    as its own sentence and every per-sentence measurement is wrong.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    parts = re.split(r"\n[ \t]*\n+", text)
    joined = [re.sub(r"\s*\n\s*", " ", p).strip() for p in parts]
    return "\n\n".join(p for p in joined if p).strip()


def inline_inputs(text, base, depth=0, seen=None):
    """Splice in \\input and \\include files so a multi-file paper is measured whole."""
    if depth > 4:
        return text
    seen = seen if seen is not None else set()

    def repl(match):
        name = match.group(1).strip()
        for candidate in (name, name + ".tex"):
            target = os.path.normpath(os.path.join(base, candidate))
            if os.path.isfile(target) and target not in seen:
                seen.add(target)
                with open(target, "r", encoding="utf-8", errors="replace") as fh:
                    child = fh.read()
                return "\n\n" + inline_inputs(child, os.path.dirname(target),
                                              depth + 1, seen) + "\n\n"
        return " "

    return re.sub(r"\\(?:input|include)\{([^}]*)\}", repl, text)


def strip_latex(text, keep_captions=False, keep_abstract=True):
    """Return (prose, section_titles, markup_counts) for a LaTeX source."""
    counts = {"lists": 0, "emphasis": 0, "captions": 0, "footnotes": 0,
              "display_math": 0, "inline_math": 0, "citations": 0}

    text = re.sub(r"(?m)(?<!\\)%.*$", "", text)
    body = re.search(r"\\begin\{document\}(.*?)(?:\\end\{document\}|\Z)", text, re.S)
    if body:
        text = body.group(1)

    if not keep_abstract:
        text = re.sub(r"\\begin\{abstract\}.*?\\end\{abstract\}", " ", text, flags=re.S)

    counts["captions"] = len(re.findall(r"\\caption\{", text))
    counts["footnotes"] = len(re.findall(r"\\footnote\{", text))
    counts["citations"] = len(re.findall(
        r"\\(?:cite|citep|citet|citeauthor|citeyear|parencite|textcite)\*?[\[{]", text))
    counts["emphasis"] = len(re.findall(r"\\(?:textbf|emph|textit|underline)\{", text))

    if not keep_captions:
        text = re.sub(r"\\caption\{(?:[^{}]|\{[^{}]*\})*\}", " ", text)
    text = re.sub(r"\\footnote\{(?:[^{}]|\{[^{}]*\})*\}", " ", text)

    for env in LATEX_DROP_ENVS:
        pattern = r"\\begin\{" + re.escape(env) + r"\}.*?\\end\{" + re.escape(env) + r"\}"
        counts["display_math"] += len(re.findall(pattern, text, flags=re.S))
        text = re.sub(pattern, " " + MATH_TOKEN + " ", text, flags=re.S)

    counts["lists"] = len(re.findall(r"\\begin\{(?:itemize|enumerate|description)\}", text))
    text = re.sub(r"\\(?:begin|end)\{(?:itemize|enumerate|description)\}", " ", text)
    text = re.sub(r"\\item\b(?:\[[^\]]*\])?", " ", text)

    text = re.sub(r"\\(?:label|ref|eqref|cref|Cref|autoref|pageref|nameref)\{[^}]*\}",
                  " " + REF_TOKEN + " ", text)
    text = re.sub(r"\\(?:cite|citep|citet|citeauthor|citeyear|parencite|textcite)\*?"
                  r"(?:\[[^\]]*\])*\{[^}]*\}", " " + CITE_TOKEN + " ", text)
    text = re.sub(r"\\(?:input|include|includegraphics|bibliography|bibliographystyle|"
                  r"usepackage|documentclass|newcommand|renewcommand|def|setlength|"
                  r"vspace|hspace|bibliographystyle)(?:\[[^\]]*\])?\{[^}]*\}", " ", text)
    text = re.sub(r"\\(?:verb|lstinline)\|[^|]*\|", " " + CODE_TOKEN + " ", text)

    n_display = len(re.findall(r"\\\[.*?\\\]|\$\$.*?\$\$", text, flags=re.S))
    counts["display_math"] += n_display
    text = re.sub(r"\\\[.*?\\\]", " " + MATH_TOKEN + " ", text, flags=re.S)
    text = re.sub(r"\$\$.*?\$\$", " " + MATH_TOKEN + " ", text, flags=re.S)
    counts["inline_math"] = len(re.findall(r"(?<!\\)\$[^$]{1,400}?(?<!\\)\$", text, flags=re.S))
    text = re.sub(r"(?<!\\)\$[^$]{1,400}?(?<!\\)\$", " " + MATH_TOKEN + " ", text, flags=re.S)

    sections = re.findall(r"\\(?:sub)*section\*?\{([^}]*)\}", text)
    text = re.sub(r"\\(?:sub)*section\*?\{[^}]*\}", "\n\n", text)
    text = re.sub(r"\\(?:paragraph|subparagraph)\*?\{([^}]*)\}", r"\1.", text)

    for _ in range(4):
        text = re.sub(r"\\(?:emph|textit|textbf|texttt|textsc|textsf|underline|mbox|"
                      r"text|mathrm|textnormal)\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\[a-zA-Z@]+\*?(?:\[[^\]]*\])?", " ", text)
    text = re.sub(r"[{}~&]", " ", text)
    text = re.sub(r"\\\\", " ", text)
    return unwrap_lines(text), sections, counts


def strip_markdown(text):
    counts = {"lists": 0, "emphasis": 0, "captions": 0, "footnotes": 0,
              "display_math": 0, "inline_math": 0, "citations": 0}
    counts["lists"] = len(re.findall(r"(?m)^\s*(?:[-*+]|\d+\.)\s+\S", text))
    counts["emphasis"] = len(re.findall(r"\*\*[^*]+\*\*|__[^_]+__", text))
    sections = re.findall(r"(?m)^#{1,6}\s+(.*)$", text)

    text = re.sub(r"```.*?```", " " + CODE_TOKEN + " ", text, flags=re.S)
    text = re.sub(r"`[^`]*`", " " + CODE_TOKEN + " ", text)
    text = re.sub(r"(?m)^\s*\|.*\|\s*$", " ", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    counts["display_math"] = len(re.findall(r"\$\$.*?\$\$", text, flags=re.S))
    text = re.sub(r"\$\$.*?\$\$", " " + MATH_TOKEN + " ", text, flags=re.S)
    counts["inline_math"] = len(re.findall(r"(?<!\\)\$[^$\n]{1,200}?(?<!\\)\$", text))
    text = re.sub(r"(?<!\\)\$[^$\n]{1,200}?(?<!\\)\$", " " + MATH_TOKEN + " ", text)
    text = re.sub(r"(?m)^#{1,6}\s+.*$", "\n", text)
    text = re.sub(r"(?m)^\s*(?:[-*+]|\d+\.)\s+", "", text)
    text = re.sub(r"(?m)^\s*>\s?", "", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"(?<!\w)[*_]([^*_]+)[*_](?!\w)", r"\1", text)
    return unwrap_lines(text), sections, counts


def strip_pdf(path, filter_mode="draft", extractor=None, draft_min_words=15):
    """Return (prose, section_titles, counts) for a PDF.

    This reuses `tools/pdf_prose_extract.py`, the same code that built the published
    paper reference values, so a PDF draft is measured the way the reference papers
    were. That matters: a different extraction would shift every word-normalized rate.

    `filter_mode` chooses which paragraphs count as prose:

      "corpus"  the exact filter used to build the reference corpus. Most comparable,
                but it requires two or more sentences and terminal punctuation, so on a
                real paper it keeps only a small share of the text. Measured on one
                18-page paper: 28 of 483 paragraphs, 2,253 of 7,899 words.
      "draft"   the default. Rejects captions, list items, theorem blocks, equation and
                digit heavy text, citation dense text, URLs, all caps and front matter,
                and anything that does not end in terminal punctuation or does not begin
                with a capital, but keeps short and single-sentence prose above
                `draft_min_words`. This is what you want when checking your own paper.
      "all"     every reflowed paragraph, including list items and equation remnants.
                Use only to see what the extractor produced.

    Requires `pdftotext` on PATH.
    """
    import importlib.util

    if filter_mode not in ("corpus", "draft", "all"):
        raise ValueError("filter_mode must be corpus, draft or all")

    counts = {"lists": 0, "emphasis": 0, "captions": 0, "footnotes": 0,
              "display_math": 0, "inline_math": 0, "citations": 0,
              "pdf_pages": 0, "paragraphs_found": 0, "paragraphs_kept": 0,
              "paragraphs_rejected": 0, "filter_mode": filter_mode}

    if extractor is None:
        here = os.path.dirname(os.path.abspath(__file__))
        candidates = [
            os.path.normpath(os.path.join(here, "..", "pdf_prose_extract.py")),
            os.path.normpath(os.path.join(here, "pdf_prose_extract.py")),
        ]
        module_path = next((c for c in candidates if os.path.isfile(c)), None)
        if module_path is None:
            raise RuntimeError(
                "pdf_prose_extract.py not found. Expected it beside the tools directory, "
                f"looked in: {candidates}")
        spec = importlib.util.spec_from_file_location("pdf_prose_extract", module_path)
        extractor = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(extractor)

    code, text = extractor.run_pdftotext(path)
    if code != 0 or not text.strip():
        raise RuntimeError(
            f"pdftotext failed on {path} (exit {code}). Check that pdftotext is on PATH "
            f"and that the PDF contains a text layer rather than page images.")

    pages = text.split("\f")
    counts["pdf_pages"] = len(pages)
    pages = extractor.strip_repeated_lines(pages)
    typical = extractor.document_line_width(pages)

    numbered = []
    for page_index, page in enumerate(pages, start=1):
        for line in page.splitlines():
            numbered.append((page_index, line))

    paragraphs = extractor.reflow_paragraphs(numbered, typical)
    paragraphs, n_merges = _merge_split_paragraphs(paragraphs)
    counts["page_break_merges"] = n_merges

    # In draft mode a short paragraph and a one-sentence paragraph are ordinary prose,
    # so those two rejections are dropped. Every other rule stays, because the rest
    # catch genuine non-prose: captions, list items, equation remnants and fragments a
    # column break split in half.
    draft_ignorable = {"too_short", "single_sentence"}

    sections, kept, rejected = [], [], []
    for page_marker, body in paragraphs:
        if page_marker == "__HEADING__":
            sections.append(body.strip())
            continue
        cleaned = extractor.clean_text(body)
        if not cleaned:
            continue
        counts["paragraphs_found"] += 1
        if filter_mode == "all":
            kept.append(cleaned)
            continue
        reasons = extractor.gate(cleaned)
        if filter_mode == "draft":
            reasons = [r for r in reasons if r not in draft_ignorable]
            if len(cleaned.split()) < draft_min_words:
                reasons.append("below_draft_min_words")
        if reasons:
            rejected.append((cleaned, reasons))
        else:
            kept.append(cleaned)

    counts["paragraphs_kept"] = len(kept)
    counts["paragraphs_rejected"] = len(rejected)
    counts["reject_reasons"] = _reason_counts(rejected)
    counts["citations"] = sum(len(re.findall(r"\[\d+[\],]", p)) for p in kept)

    return "\n\n".join(kept), sections, counts


def _merge_split_paragraphs(paragraphs, max_passes=3):
    """Rejoin a paragraph a page or column break cut in half.

    A sentence that runs across a page or column boundary arrives as two pieces: the
    first does not end in terminal punctuation and the second starts lowercase. Both
    halves then fail the prose filter, so the text is lost twice over. Measured on one
    18-page paper, repairing these recovered about a third of the body prose.

    A heading between the halves blocks the join, because that is a real boundary.
    """
    ends_sentence = re.compile(r"[.!?][\"')\]]?\s*$")
    starts_lower = re.compile(r"^[a-z(\[]")
    merges = 0
    for _ in range(max_passes):
        out, changed = [], False
        i = 0
        while i < len(paragraphs):
            marker, body = paragraphs[i]
            if (marker != "__HEADING__" and i + 1 < len(paragraphs)
                    and paragraphs[i + 1][0] != "__HEADING__"
                    and body and not ends_sentence.search(body)
                    and starts_lower.match(paragraphs[i + 1][1] or "")):
                nxt = paragraphs[i + 1][1]
                if body.endswith("-"):
                    joined = body[:-1] + nxt
                else:
                    joined = body + " " + nxt
                out.append((marker, joined))
                i += 2
                merges += 1
                changed = True
                continue
            out.append((marker, body))
            i += 1
        paragraphs = out
        if not changed:
            break
    return paragraphs, merges


def _reason_counts(rejected):
    tally = {}
    for _, reasons in rejected:
        for r in reasons:
            key = re.sub(r"_[\d.]+$", "", r)
            tally[key] = tally.get(key, 0) + 1
    return dict(sorted(tally.items(), key=lambda kv: -kv[1]))


def split_sections(raw, kind):
    """Split a raw source into (title, depth, chunk) pieces for per-section reporting."""
    if kind == "latex":
        pattern = re.compile(r"\\(sub)*section\*?\{([^}]*)\}")
        marks = [(m.start(), m.group(2).strip(), 1 + (m.group(0).count("sub")))
                 for m in pattern.finditer(raw)]
    else:
        pattern = re.compile(r"(?m)^(#{1,6})\s+(.*)$")
        marks = [(m.start(), m.group(2).strip(), len(m.group(1)))
                 for m in pattern.finditer(raw)]
    if not marks:
        return [("whole document", 0, raw)]
    chunks = []
    if marks[0][0] > 0:
        chunks.append(("front matter", 0, raw[: marks[0][0]]))
    for i, (pos, title, depth) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(raw)
        chunks.append((title, depth, raw[pos:end]))
    return chunks


def protected_spans(raw):
    """Record spans that must survive an edit unchanged, with offsets."""
    found = []
    for name, pattern in PROTECTED_PATTERNS:
        for m in re.finditer(pattern, raw):
            value = m.group(0).strip()
            if value:
                found.append({"kind": name, "value": value,
                              "start": m.start(), "end": m.end()})
    return found


def load(path, keep_captions=False, keep_abstract=True, pdf_filter_mode="draft"):
    """Return (prose, raw, kind, sections, markup_counts).

    Accepts LaTeX (.tex, .ltx), Markdown (.md), plain text (.txt) and PDF (.pdf).
    A PDF needs `pdftotext` on PATH and is extracted with the same code that built the
    published paper reference values. See strip_pdf for the filter modes.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        prose, sections, counts = strip_pdf(path, filter_mode=pdf_filter_mode)
        # `raw` is the extracted prose for a PDF: there is no source markup to inspect,
        # so a rule that looks for LaTeX commands has nothing to find and must not be
        # reported as a clean result.
        return prose, prose, "pdf", sections, counts

    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        raw = fh.read()
    kind = "latex" if ext in (".tex", ".ltx") else "markdown"
    if kind == "latex":
        raw = inline_inputs(raw, os.path.dirname(os.path.abspath(path)))
        prose, sections, counts = strip_latex(raw, keep_captions, keep_abstract)
    else:
        prose, sections, counts = strip_markdown(raw)
    return prose, raw, kind, sections, counts


def _cli(argv=None):
    """Extract prose to a text file. Used to convert a PDF before a remote check."""
    import argparse
    ap = argparse.ArgumentParser(description="Extract body prose from a paper source.")
    ap.add_argument("path", help="a .tex, .md, .txt or .pdf file")
    ap.add_argument("--out", required=True, help="where to write the extracted prose")
    ap.add_argument("--pdf-filter", choices=["draft", "corpus", "all"], default="draft",
                    help="PDF only: which paragraphs count as prose. draft is the "
                         "default, corpus matches the reference build exactly, all keeps "
                         "everything the extractor produced")
    args = ap.parse_args(argv)

    prose, _, kind, sections, counts = load(args.path, pdf_filter_mode=args.pdf_filter)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(prose)
    words = len([w for w in prose.split() if any(c.isalpha() for c in w)])
    print(f"kind: {kind}")
    print(f"prose words: {words}")
    print(f"sections found: {len(sections)}")
    if kind == "pdf":
        print(f"filter mode: {counts['filter_mode']}")
        print(f"pages: {counts['pdf_pages']}")
        print(f"paragraphs found: {counts['paragraphs_found']}, "
              f"kept {counts['paragraphs_kept']}, "
              f"rejected {counts['paragraphs_rejected']}")
        if counts.get("reject_reasons"):
            top = list(counts["reject_reasons"].items())[:6]
            print("top reject reasons: " +
                  ", ".join(f"{k} {v}" for k, v in top))
    print(f"written: {args.out}")


if __name__ == "__main__":
    _cli()
