"""ParaReval loader for the v7 paragraph operations. Standard library only.

Created UTC .

ParaReval (arXiv 2506.04772) stores one row per pairwise human comparison: one source paragraph,
one author instruction (`pararev_annot` = annot_1 or annot_2), and the revisions of two editing
models (`model_A_paragraph`, `model_B_paragraph`). Each paragraph and instruction has three such
rows covering six models, so every model revision must be collected once from the A and B sides.

What this module does:

1. Reads only the paragraphs that a text-free split manifest assigns to an allowed split. By default
   only `plumbing` is allowed. Reading `sealed_evaluation` needs an explicit `allow_sealed=True`,
   which no test and no plumbing script passes. A sealed row is parsed only far enough to read its
   `id_paragraph` and is then discarded.
2. Groups rows by (paragraph, instruction), checks that the source paragraph, author reference,
   instruction text and intention labels agree across the rows, and deduplicates model revisions.
   The same model appearing twice with identical text is one revision; with different text the
   group is marked `revision_conflict`.
3. Maps the intention labels to an operation. Content-changing intentions (`Content_addition`,
   `Content_deletion`, `Content_substitution`, `Development`) go to the separate
   `intentional_content_change` track and are never passed to the preservation contract.
   `Concision` maps to `compress_paragraph`; `Rewriting_light`, `Rewriting_medium` and
   `Rewriting_heavy` map to `rewrite_paragraph`. An unknown label raises an error.
4. Adds the unchanged source as a no-edit reference revision for every group.

Human judgments are carried in a separate field and are never read by operation selection,
deduplication or the contract call.
"""
import collections
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from . import preservation_contract as pc  # noqa: E402

ALLOWED_DEFAULT = ("plumbing",)
SEALED = "sealed_evaluation"
CONTENT_CHANGE_LABELS = frozenset({"Content_addition", "Content_deletion", "Content_substitution",
                                   "Development"})
REWRITE_LABELS = frozenset({"Rewriting_light", "Rewriting_medium", "Rewriting_heavy"})
COMPRESS_LABELS = frozenset({"Concision"})
KNOWN_LABELS = CONTENT_CHANGE_LABELS | REWRITE_LABELS | COMPRESS_LABELS
INTENTIONAL = "intentional_content_change"
PRESERVATION = "content_preserving_instruction"
UNCHANGED_MODEL = "__unchanged_source__"
REQUIRED_FIELDS = ("id_paragraph", "pararev_annot", "model_A", "model_B", "original_paragraph",
                   "reference_paragraph", "model_A_paragraph", "model_B_paragraph", "labels",
                   "instruction")
EXPECTED_MODELS = 6


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_split(path):
    """Return {id_paragraph: split} from a text-free split manifest (one JSON object per line)."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            pid, split = r["id_paragraph"], r["split"]
            if out.get(pid, split) != split:
                raise ValueError("paragraph %s assigned to two splits" % pid)
            out[pid] = split
    return out


def map_instruction(labels):
    """Map ParaReval intention labels to (track, operation). Content change takes precedence."""
    labels = list(labels)
    if not labels:
        raise ValueError("revision has no intention label")
    unknown = sorted(set(labels) - KNOWN_LABELS)
    if unknown:
        raise ValueError("unmapped intention label(s): %s" % unknown)
    s = set(labels)
    if s & CONTENT_CHANGE_LABELS:
        return INTENTIONAL, None
    if s & COMPRESS_LABELS:
        return PRESERVATION, "compress_paragraph"
    return PRESERVATION, "rewrite_paragraph"


def iter_rows(path, split_map, allowed_splits=ALLOWED_DEFAULT, allow_sealed=False, stats=None):
    """Yield rows whose paragraph is in an allowed split. Sealed rows are dropped unread."""
    allowed = set(allowed_splits)
    if SEALED in allowed and not allow_sealed:
        raise PermissionError("sealed_evaluation rows need allow_sealed=True")
    stats = stats if stats is not None else collections.Counter()
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f):
            if not line.strip():
                stats["blank_lines"] += 1
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                stats["unparseable_lines"] += 1
                continue
            split = split_map.get(r.get("id_paragraph"))
            if split is None:
                stats["rows_unmapped_paragraph"] += 1
                continue
            if split not in allowed:
                stats["rows_dropped_split_%s" % split] += 1
                continue
            missing = [k for k in REQUIRED_FIELDS if k not in r]
            if missing:
                stats["rows_missing_fields"] += 1
                continue
            stats["rows_kept"] += 1
            r["_line"] = n
            r["_split"] = split
            yield r


def _side(r, side):
    ev = r.get("eval_annotation") or {}
    return {"correctness": ev.get("correctness_" + side), "relatedness": ev.get("relatedness_" + side),
            "id_pairing": r.get("id_pairing"), "side": side}


def build_groups(rows):
    """Group rows by (paragraph, instruction) and deduplicate model revisions."""
    raw = collections.OrderedDict()
    for r in rows:
        raw.setdefault((r["id_paragraph"], r["pararev_annot"]), []).append(r)
    groups = []
    for (pid, annot), rs in raw.items():
        status = []
        for field in ("original_paragraph", "reference_paragraph", "instruction"):
            if len({sha256_text(x[field]) for x in rs}) != 1:
                status.append("inconsistent_" + field)
        if len({tuple(sorted(x["labels"])) for x in rs}) != 1:
            status.append("inconsistent_labels")
        try:
            track, operation = map_instruction(rs[0]["labels"])
        except ValueError:
            track, operation = None, None
            status.append("unmapped_label")
        by_model = collections.OrderedDict()
        mentions = 0
        for r in rs:
            for side in ("A", "B"):
                model, text = r["model_" + side], r["model_%s_paragraph" % side]
                mentions += 1
                h = sha256_text(text)
                rec = by_model.get(model)
                if rec is None:
                    by_model[model] = {"model": model, "text": text, "text_sha256": h, "mentions": 1,
                                       "human_judgments": [_side(r, side)]}
                elif rec["text_sha256"] == h:
                    rec["mentions"] += 1
                    rec["human_judgments"].append(_side(r, side))
                else:
                    rec.setdefault("conflicting_sha256", []).append(h)
                    if "revision_conflict" not in status:
                        status.append("revision_conflict")
        if len(by_model) != EXPECTED_MODELS:
            status.append("model_count_%d" % len(by_model))
        source = rs[0]["original_paragraph"]
        revisions = []
        for rec in by_model.values():
            rec = dict(rec)
            rec["empty"] = not rec["text"].strip()
            revisions.append(rec)
        revisions.append({"model": UNCHANGED_MODEL, "text": source, "text_sha256": sha256_text(source),
                          "mentions": 0, "human_judgments": [], "empty": not source.strip()})
        groups.append({
            "id_paragraph": pid, "pararev_annot": annot, "split": rs[0]["_split"],
            "labels": sorted(rs[0]["labels"]), "track": track, "operation": operation,
            "source": source, "source_sha256": sha256_text(source),
            "reference_sha256": sha256_text(rs[0]["reference_paragraph"]),
            "instruction_sha256": sha256_text(rs[0]["instruction"]),
            "rows": len(rs), "model_mentions": mentions, "revisions": revisions,
            "status": status or ["ok"],
        })
    return groups


def check_revision(group, revision, backends=None):
    """Run the preservation contract for one revision, or report why it is not checked."""
    if group["track"] != PRESERVATION or group["operation"] is None:
        return {"status": "not_checked", "reason": group["track"] or "unmapped_label"}
    if revision["empty"]:
        return {"status": "not_checked", "reason": "empty_revision"}
    r = pc.check(group["source"], revision["text"], group["operation"], backends=backends)
    o = pc.operation_report(group["source"], revision["text"], group["operation"])
    return {"status": r["status"], "decision": r["decision"], "exact_decision": r["exact_decision"],
            "problem_categories": pc.rejected_categories(r), "warning_categories": pc.warning_categories(r),
            "operation_fulfilled": o["operation_fulfilled"], "author_review_required": r["author_review_required"],
            "length_ratio": o["length_ratio"], "backend_status": r["backend_status"]}


def summarize(groups, row_stats, checks=None):
    """Text-free summary: counts and hashes only, no paragraph, revision or instruction text."""
    s = {"row_stats": dict(sorted(row_stats.items())), "groups": len(groups),
         "paragraphs": len({g["id_paragraph"] for g in groups}),
         "groups_by_track": dict(collections.Counter(str(g["track"]) for g in groups)),
         "groups_by_operation": dict(collections.Counter(str(g["operation"]) for g in groups)),
         "group_status": dict(collections.Counter(st for g in groups for st in g["status"])),
         "rows_per_group": dict(collections.Counter(str(g["rows"]) for g in groups)),
         "model_mentions_per_group": dict(collections.Counter(str(g["model_mentions"]) for g in groups)),
         "distinct_model_revisions_per_group": dict(collections.Counter(
             str(sum(1 for r in g["revisions"] if r["model"] != UNCHANGED_MODEL)) for g in groups)),
         "model_revisions": sum(1 for g in groups for r in g["revisions"] if r["model"] != UNCHANGED_MODEL),
         "empty_model_revisions": sum(1 for g in groups for r in g["revisions"]
                                      if r["model"] != UNCHANGED_MODEL and r["empty"]),
         "revisions_identical_to_source": sum(1 for g in groups for r in g["revisions"]
                                              if r["model"] != UNCHANGED_MODEL and r["text_sha256"] == g["source_sha256"]),
         "label_sets": dict(collections.Counter("+".join(g["labels"]) for g in groups))}
    if checks is not None:
        agg = collections.defaultdict(collections.Counter)
        for (op, kind), res in checks:
            key = "%s|%s" % (op, kind)
            agg[key]["status=" + res["status"]] += 1
            if res.get("operation_fulfilled") is not None:
                agg[key]["operation_fulfilled=%s" % res["operation_fulfilled"]] += 1
            for cat in res.get("problem_categories", []):
                agg[key]["problem=" + cat] += 1
            if "reason" in res:
                agg[key]["reason=" + res["reason"]] += 1
        s["contract_smoke_counts"] = {k: dict(sorted(v.items())) for k, v in sorted(agg.items())}
    return s
