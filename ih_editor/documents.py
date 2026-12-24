"""Portable local document reading for user reference corpora."""
from __future__ import annotations

from pathlib import Path
import re

TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".tex"}


def read_document(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in TEXT_SUFFIXES:
        return path.read_text(encoding="utf-8")
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ImportError("PDF references require pypdf. Install deslopper[analysis].") from exc
        reader = PdfReader(str(path))
        pages = []
        for page in reader.pages:
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(text)
        return "\n\n".join(pages)
    raise ValueError("unsupported reference document: " + str(path))


def iter_documents(directory: Path):
    for path in sorted(p for p in directory.rglob("*") if p.is_file()
                       and (p.suffix.lower() in TEXT_SUFFIXES or p.suffix.lower() == ".pdf")):
        yield path, read_document(path)


def paragraphs(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
