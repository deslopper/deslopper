"""Numeric modifier construction check.

A maintainer asked for natural numerical modifier phrasing, naming "with a model width of
128 and two layers" as the attested target. Corpus measurement (pre-2023 human
reference, 1,323 human docs vs 149 flagged docs) decides what to flag:

  - a single hyphenated premodifier ("a 2-layer model", "128-dimensional") is NORMAL
    human usage: 342 human vs 44 flagged occurrences. It is NOT flagged.
  - the attested postmodifier form ("width of 128", "with N layers", "hidden size of N")
    is human-attested: 69 human vs 0 flagged occurrences. It is the suggested target.
  - genuinely compressed stacks are essentially absent from human writing: a bare
    numeric stack ("128 width 2 layer") appears 2 times in 1,323 human docs, and three
    or more hyphenated numeric premodifiers on one noun 2 times. These ARE flagged,
    because they are not attested human academic prose and are hard to read.

So this check fires only on the compressed stacks and offers the attested postmodifier
alternative. It never fires on a single hyphenated or postmodifier form. No model or
network dependency is used.
"""
import re

_UNITS = r"(?:layer|layers|dimensional|dim|head|heads|hidden|unit|units|width|channel|channels|block|blocks)"

# Two bare numeric-unit modifiers in a row: "128 width 2 layer", "2 layer 128 hidden".
_BARE_STACK = re.compile(r"\b\d+\s+%s\s+\d+\s+%s\b" % (_UNITS, _UNITS), re.I)
# Three or more hyphenated numeric premodifiers stacked on one noun.
_HYPHEN_TRIPLE = re.compile(r"(?:\b\d+-%s\b[ ,]+){3,}" % _UNITS, re.I)

ATTESTED_ALTERNATIVE = ("with a model width of 128 and two layers; a model with a hidden "
                        "size of 256 and four layers (attested postmodifier forms: 69 "
                        "human vs 0 flagged occurrences in the pre-2023 reference)")


def _row(key, span, anchor):
    return {"source": "numeric_modifiers", "key": key,
            "text": ("Compressed numeric modifier stack: \"%s\". This construction is "
                     "essentially absent from pre-2023 human academic writing (2 occurrences "
                     "in 1,323 human documents). Prefer an attested postmodifier form, for "
                     "example %s. Keep every number, unit and technical term exactly."
                     % (span, ATTESTED_ALTERNATIVE)),
            "kind": "processing", "evidence_strength": 1.5, "anchor": anchor,
            "raw": {"span": span}, "status": "unresolved", "disposition_reason": None}


def numeric_modifier_findings(text):
    """Return findings for compressed numeric modifier stacks only. Never fires on a
    single hyphenated premodifier or a postmodifier form."""
    rows = []
    seen = set()
    for m in _BARE_STACK.finditer(text or ""):
        span = m.group(0)
        if span.lower() in seen:
            continue
        seen.add(span.lower())
        rows.append(_row("bare_stack:%s" % span.lower().replace(" ", "_"), span,
                         "numeric:bare:%d" % m.start()))
    for m in _HYPHEN_TRIPLE.finditer(text or ""):
        span = m.group(0).strip().strip(",")
        key = "hyphen_triple:%s" % re.sub(r"\s+", "_", span.lower())
        if key in seen:
            continue
        seen.add(key)
        rows.append(_row(key, span, "numeric:triple:%d" % m.start()))
    return rows
