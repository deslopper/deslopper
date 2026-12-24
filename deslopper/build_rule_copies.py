"""Generate the standalone-prompt preservation-contract section from the shared rule files.

The standalone prompt and the portable scanner must not carry hand-copied word lists. This script
renders rules/preservation_rules.json and rules/edit_operations.json into one Markdown section
that can be pasted into a new stamped edition of the standalone prompt. The section records the
sha256 of both rule files, and --check fails when a generated file no longer matches the rules.

The portable level uses preservation_contract.py directly (standard library only), so it needs no
generated copy.

Usage:
  deslop prompt contract --out FILE           # writes the generated contract section to FILE (never overwrites)
  deslop prompt contract --check FILE         # exit 1 if FILE was generated from different rules
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import socket
import sys


def _read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


HERE = os.path.dirname(os.path.abspath(__file__))
RULES = os.path.join(HERE, "rules", "preservation_rules.json")
OPS = os.path.join(HERE, "rules", "edit_operations.json")

CATEGORY_TITLES = {
    "negation": "Negation", "modality_qualification": "Modality and qualification", "condition": "Conditions",
    "causality": "Causality, concession and contrast", "agency": "Agency", "commitment": "Commitment",
    "logical_sign": "Quantifiers and scope", "result_direction": "Result direction",
}


def sha(path):
    return hashlib.sha256(_read_bytes(path)).hexdigest()


def render():
    rules = _read_json(RULES)
    ops = _read_json(OPS)
    L = []
    L.append("## Preservation contract (generated; do not edit by hand)")
    L.append("")
    L.append("rules_sha256: %s" % sha(RULES))
    L.append("ops_sha256: %s" % sha(OPS))
    L.append("")
    L.append("Every proposed edit names one operation from the operation table. Compare the original unit with the "
             "edited unit. Reject the edit if any check below fails. Return the original text with the reason. "
             "Passing these checks does not prove that meaning was preserved; read the edit as well.")
    L.append("")
    L.append("### 1. Expression classes that must keep the same count")
    L.append("")
    L.append("Lowercase both texts and expand contractions (n't to not, cannot to can not). Count each class, "
             "matching the longest expression first, so `no more than` counts once as AT_MOST and not as negation. "
             "Expressions in the same class are interchangeable (`approximately` and `about`). The edit fails when "
             "any class count changes.")
    L.append("")
    for cat, spec in rules["count_categories"].items():
        L.append("**%s.** %s" % (CATEGORY_TITLES.get(cat, cat), spec["description"]))
        L.append("")
        L.append("| Class | Expressions |")
        L.append("|---|---|")
        for cls, exprs in spec["classes"].items():
            L.append("| %s | %s |" % (cls, ", ".join("`%s`" % e for e in exprs)))
        L.append("")
    L.append("### 2. Swaps that reverse a relation or a result")
    L.append("")
    L.append("The edit fails when words on one side lose occurrences that words on the other side gain.")
    L.append("")
    for cat, spec in rules["swap_categories"].items():
        L.append("**%s.**" % CATEGORY_TITLES.get(cat, cat))
        L.append("")
        for a, b in spec["pairs"]:
            L.append("- %s  versus  %s" % (" / ".join(a), " / ".join(b)))
        L.append("")
    L.append("### 3. Names, numbers, units and protected spans")
    L.append("")
    L.append("- Names: %s Words in this list are never treated as names: %s." % (
        rules["names"]["description"], ", ".join(rules["names"]["common_capitalized_words"])))
    L.append("- Numbers: every number, with its unit, must appear the same number of times. Spelled numbers count "
             "as digits (%s). Units: %s." % (", ".join("%s=%s" % kv for kv in rules["spelled_numbers"].items()),
                                             ", ".join(rules["units"])))
    L.append("- Protected spans (citations, URLs, math, code, quotations, cross-references) must appear unchanged; "
             "a change of order is reported for author review.")
    L.append("- Near spelling: an added word of %d or more letters that shares its first %d letters with a removed "
             "word and is within edit distance %d fails, unless it is an inflection, a derivation, a spelling "
             "variant (%s) or a spacing variant." % (
                 rules["near_spelling"]["min_length"], rules["near_spelling"]["shared_prefix"],
                 rules["near_spelling"]["max_edit_distance"],
                 ", ".join("%s/%s" % tuple(p) for p in rules["spelling_variants"])))
    L.append("- Function words (%s) may not be removed by span edits, except inside these fixed phrases: %s." % (
        ", ".join(rules["function_words"]), ", ".join(rules["function_word_exempt_phrases"])))
    L.append("")
    L.append("### 4. Operation table")
    L.append("")
    L.append("| Operation | Level | Length allowance | Comparison | Author must confirm | What it is |")
    L.append("|---|---|---|---|---|---|")
    for name, op in ops["operations"].items():
        L.append("| `%s` | %s | %s | %s | %s | %s |" % (
            name, op["level"], "none" if op["length_allowance"] is None else op["length_allowance"],
            op["comparison"], "yes" if op["author_confirmation"] else "no", op["description"]))
    L.append("")
    L.append("Deleting a sentence or paragraph is allowed only when every name, number, protected span and "
             "expression class in the deleted unit still appears in the remaining text, and at least %d percent "
             "of its content words do." % round(100 * rules["deletion_claim_set"]["min_content_coverage"]))
    basis = ops.get("paragraph_operation_basis")
    if basis:
        L.append("")
        L.append("Paragraph rewrite and compression (`rewrite_paragraph`, `compress_paragraph`):")
        L.append("")
        for key in ("comparison_unit", "function_words", "length", "must_shorten", "author_confirmation",
                    "intentional_content_change"):
            L.append("- %s" % basis[key])
    L.append("")
    L.append("### 5. Fixed phrases, non-name phrases and meaning checks")
    L.append("")
    L.append("- These phrase pairs count as the same expression before classes are counted: %s." % ", ".join(
        "`%s` = `%s`" % kv for kv in rules.get("equivalent_phrase_normalizations", {}).items()))
    L.append("- Capitalized words inside these phrases are never names: %s. A sentence-initial capitalized word "
             "ending in -ing, -ly or -ed is a name only if it has an internal capital or digit or is capitalized "
             "mid-sentence elsewhere. A sentence-initial capitalized word that is itself a checked qualifier, "
             "operator, function word or stopword (`About`, `Roughly`, `Never`) is checked as that word, not as "
             "a name. `Three-property` and `3-property` are the same name form; the number is checked as a "
             "number." % ", ".join(rules["names"].get("non_name_phrases", [])))
    L.append("- Dropping the final function word of a fixed phrase (`in addition to` to `in addition`) fails.")
    L.append("- Decision rule. Any failure of the exact checks above is an automatic veto: keep the original "
             "and give the reason. When an entailment model is available, read the edit in both directions. If "
             "either direction is below %.2f and every exact check passed, do not apply the edit automatically "
             "and do not discard it: flag it for author review with the score. Report embedding similarity "
             "only as a value; it neither rejects nor warns (minimum %.2f kept for reference). When no model "
             "is available, say so; never treat a missing check as passed or as a score of zero." % (
                 rules["entailment_backend_min"], rules["embedding_backend_min"]))
    L.append("- Entailment does not see logical operators reliably. It accepted `possible` to `impossible`, "
             "`feasible` to `infeasible` and `entailed` to `entangled` with scores above 0.96. The exact "
             "checks in sections 1 to 3 are therefore never skipped, whatever the entailment score.")
    L.append("- Entailment also rejects some acceptable edits: deleting an intensifier (`genuinely`, "
             "`crucially`), `in this paper` to `here`, and naming a referent (`a model` to `a trained "
             "classifier`). That is why a low entailment score alone is an author-review flag, not a veto.")
    L.append("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.check:
        text = _read_text(a.check)
        ok = ("rules_sha256: %s" % sha(RULES)) in text and ("ops_sha256: %s" % sha(OPS)) in text
        print("match" if ok else "MISMATCH: regenerate from the current rules")
        sys.exit(0 if ok else 1)
    if not a.out:
        sys.stdout.write(render())
        return
    out = a.out
    with open(out, "x", encoding="utf-8") as f:
        f.write(render())
    print(out)


if __name__ == "__main__":
    main()
