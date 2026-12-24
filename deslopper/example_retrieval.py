"""Attested pre-2023 example retrieval for the actor and style critic.

A confirmed design requirement is specific: critics and the actor
must receive substantial, attested, pre-2023 human constructions drawn from
independent papers, never invented and never reduced to pithy snippets. Earlier
stages passed the actor a summarized taxonomy and short BEFORE/AFTER fragments; no
full human paragraph from a real pre-2023 paper ever reached the rewrite path.

This module reads the raw human reference corpus, keeps only the pre-2023 human
side, splits each document into complete paragraphs, and retrieves several full
paragraphs drawn from at least ``k_papers`` distinct papers for a given finding. It
never returns contrast (model-written or suspected) text and never truncates a
paragraph. The same retrieved set is handed to both the planning/style critic and
the actor, so the two reason over identical evidence.

No model, parser or network dependency is used, so retrieval is exercisable offline.
"""
from collections import defaultdict

from . import artifacts as A

# The human reference corpus labels pre-LLM academic prose with these era tags.
PRE2023_ERAS = ("2018", "2022")
# A "substantial" example is a full paragraph, not a one-line snippet, and not a
# page-length block that would crowd the prompt.
MIN_WORDS = 40
MAX_WORDS = 240


def _paragraphs(text):
    """Split a document into complete paragraphs, preserving each one whole."""
    parts = [p.strip() for p in text.split("\n\n") if p.strip()]
    if len(parts) <= 1:
        # Single-block documents (citation-stripped LaTeX bodies) have no blank
        # lines; fall back to sentence-grouped passages so examples stay whole
        # sentences rather than arbitrary cuts.
        parts = A.chunks(text, size=90)
    return parts


class ExampleCorpus:
    """An index of complete pre-2023 human paragraphs, grouped by paper."""

    def __init__(self, items):
        self.items = items  # each: doc_id, field, era, text, n_words, para_index

    @property
    def paper_ids(self):
        return sorted({it["doc_id"] for it in self.items})

    @classmethod
    def load(cls, path, eras=PRE2023_ERAS, min_words=MIN_WORDS, max_words=MAX_WORDS):
        """Build the index from a JSONL corpus, keeping only pre-2023 human paragraphs."""
        items = []
        for n, r in enumerate(A.read_corpus(path)):
            if r.get("side") != "human":
                continue  # never offer contrast (model-written) text as a human example
            if eras and r.get("era") not in eras:
                continue  # post-2023 human text is not the pre-2023 reference
            field = r.get("field") or "general"
            doc_id = r.get("doc_id") or ("doc_%d" % n)
            for i, para in enumerate(_paragraphs(r["text"])):
                count = len(para.split())
                if count < min_words or count > max_words:
                    continue
                items.append({"doc_id": doc_id, "field": field, "era": r.get("era"),
                              "text": para, "n_words": count, "para_index": i})
        return cls(items)

    def retrieve(self, field=None, probe=None, k_papers=3, per_paper=1):
        """Return complete example paragraphs from at least ``k_papers`` distinct papers.

        ``field`` scopes to the matching field when the scoped pool still holds at
        least ``k_papers`` papers; otherwise it widens across fields rather than
        returning too few. ``probe`` is an optional ``text -> score`` callable that
        ranks paragraphs by how strongly they exhibit the targeted human
        construction; paragraphs it scores at or below zero are skipped. With no
        probe, longer substantial paragraphs rank first. ``per_paper`` caps how many
        paragraphs a single paper may contribute, so examples stay diverse.
        """
        pool = [it for it in self.items if field is None or it["field"] == field]
        if len({it["doc_id"] for it in pool}) < k_papers:
            pool = list(self.items)

        scored = []
        for it in pool:
            score = probe(it["text"]) if probe is not None else float(it["n_words"])
            scored.append((score, it))
        scored.sort(key=lambda sx: (-sx[0], sx[1]["doc_id"], sx[1]["para_index"]))

        chosen, per_doc, docs = [], defaultdict(int), []
        for score, it in scored:
            if probe is not None and score <= 0:
                continue
            if per_doc[it["doc_id"]] >= per_paper:
                continue
            per_doc[it["doc_id"]] += 1
            chosen.append(it)
            if it["doc_id"] not in docs:
                docs.append(it["doc_id"])
            if len(docs) >= k_papers and len(chosen) >= k_papers:
                break
        return chosen


def distinct_papers(examples):
    return sorted({it["doc_id"] for it in examples})


def is_sufficient(examples, k_papers=3):
    """True when the examples cover at least ``k_papers`` independent papers."""
    return len(distinct_papers(examples)) >= k_papers


def render_examples(examples):
    """Render retrieved examples as a labeled, verbatim prompt block.

    Every example is a complete attested human paragraph; the paper id, field and
    era are shown so the reader can see the examples are independent and pre-2023,
    and nothing is invented.
    """
    if not examples:
        return "(no attested pre-2023 example was retrieved for this finding)"
    lines = []
    for i, it in enumerate(examples, 1):
        lines.append("EXAMPLE %d  paper=%s  field=%s  era=%s  words=%d" % (
            i, it["doc_id"], it.get("field"), it.get("era"), it["n_words"]))
        lines.append(it["text"])
        lines.append("")
    return "\n".join(lines).rstrip()
