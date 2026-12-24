"""Paragraph rewrite control loop with complete finding accounting.

This module does not choose an arbitrary number of findings. It records every
applicable result, divides the complete unresolved set into prompt-sized batches
only when needed, and keeps every unshown finding queued.
"""
import hashlib
import json
from collections import Counter, defaultdict, deque

from . import native_rewrite as nr
from .artifacts import load_artifacts
from .call_ledger import record_call
from .numeric_modifiers import numeric_modifier_findings

FINAL = {"resolved", "inapplicable", "author_review"}
PENDING = {"unresolved", "regressed", "queued", "active"}


def stable_id(source, key, paper_id, paragraph_index, anchor=None):
    """Stable across rewrites. Span wording is deliberately excluded."""
    raw = "%s|%s|%s|%s|%s" % (source, key, paper_id, paragraph_index, anchor or "paragraph")
    return "%s:%s" % (source, hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16])


def _priority(f):
    risk = {"factual": 0, "clarity": 1, "discourse": 2, "processing": 3, "style": 4}
    return (risk.get(f.get("kind"), 5), int(f.get("attempts", 0)),
            int(f.get("first_seen_round", 0)), -float(f.get("evidence_strength", 0)),
            f["source"], f["id"])


def fit_to_budget(rows, max_chars):
    """Split a selected batch into a head that fits ``max_chars`` and an overflow.

    The head always holds at least one finding, even when that finding alone exceeds
    the budget, so a single large finding is never dropped: it forms its own turn.
    The overflow is returned so the caller can keep it queued for a later turn. No
    finding is lost. A ``max_chars`` of None returns the batch unchanged.
    """
    if max_chars is None or not rows:
        return list(rows), []
    head, size = [], 0
    for row in rows:
        n = len(json.dumps(row, ensure_ascii=False))
        if head and size + n > max_chars:
            break
        head.append(row)
        size += n
    return head, list(rows[len(head):])


class FindingLedger:
    def __init__(self, paper_id, paragraph_index):
        self.paper_id = str(paper_id)
        self.paragraph_index = int(paragraph_index)
        self.rows = {}
        self.round = 0

    def ingest(self, findings):
        """Merge a complete detector pass without deleting older findings."""
        self.round += 1
        observed = set()
        for incoming in findings:
            row = dict(incoming)
            row.setdefault("id", stable_id(row["source"], row["key"], self.paper_id,
                                            self.paragraph_index, row.get("anchor")))
            observed.add(row["id"])
            old = self.rows.get(row["id"])
            if old is None:
                row.update(status=row.get("status", "unresolved"), first_seen_round=self.round,
                           last_seen_round=self.round, shown_rounds=[], attempts=0,
                           disposition_reason=row.get("disposition_reason"))
                self.rows[row["id"]] = row
                continue
            incoming_status = row.get("status", "unresolved")
            old.update({k: v for k, v in row.items() if k not in
                        ("status", "first_seen_round", "shown_rounds", "attempts")})
            old["last_seen_round"] = self.round
            if incoming_status in FINAL:
                old["status"] = incoming_status
                old["disposition_reason"] = row.get("disposition_reason")
            elif old["status"] == "resolved":
                old["status"] = "regressed"
            elif old["status"] not in FINAL:
                old["status"] = "unresolved"
        for fid, old in self.rows.items():
            if fid not in observed and old["status"] in PENDING:
                old["status"] = "resolved"
                old["disposition_reason"] = "not detected by the complete rerun"
        return self

    def dispose(self, fid, status, reason):
        if status not in FINAL | {"unresolved", "regressed"}:
            raise ValueError("invalid finding status %s" % status)
        self.rows[fid]["status"] = status
        self.rows[fid]["disposition_reason"] = reason

    def unresolved(self):
        return sorted((r for r in self.rows.values() if r["status"] in PENDING), key=_priority)

    def batches(self, max_chars=None):
        """Yield every unresolved finding once, balanced across source families.

        max_chars is a provider context constraint, not a finding-count cap. If it
        is None, all unresolved findings enter one batch.
        """
        pending = self.unresolved()
        if not pending:
            return []
        if max_chars is None:
            return [pending]
        families = defaultdict(deque)
        for row in pending:
            families[row["source"]].append(row)
        ordered = sorted(families)
        flat = []
        while any(families.values()):
            for family in ordered:
                if families[family]:
                    flat.append(families[family].popleft())
        batches, current, size = [], [], 0
        for row in flat:
            n = len(json.dumps(row, ensure_ascii=False))
            if current and size + n > max_chars:
                batches.append(current); current, size = [], 0
            current.append(row); size += n
        if current:
            batches.append(current)
        return batches

    def mark_shown(self, rows):
        for row in rows:
            stored = self.rows[row["id"]]
            stored["status"] = "active"
            stored["shown_rounds"].append(self.round)
            stored["attempts"] += 1

    def complete(self):
        return not any(r["status"] in PENDING for r in self.rows.values())

    def report(self):
        status = defaultdict(int)
        for row in self.rows.values():
            status[row["status"]] += 1
        return {"paper_id": self.paper_id, "paragraph_index": self.paragraph_index,
                "round": self.round, "complete": self.complete(),
                "status_counts": dict(status),
                "findings": sorted(self.rows.values(), key=lambda r: r["id"])}


def _family_key(rows):
    attempts = sum(int(r.get("attempts", 0)) for r in rows)
    first_seen = min(int(r.get("first_seen_round", 0)) for r in rows)
    strongest = max(float(r.get("evidence_strength", 0)) for r in rows)
    return (attempts / max(1, len(rows)), first_seen, -strongest, rows[0]["source"])


def family_batch(ledger):
    """Return every pending finding from the least-served source family."""
    by_source = defaultdict(list)
    for row in ledger.unresolved():
        by_source[row["source"]].append(row)
    if not by_source:
        return []
    return min(by_source.values(), key=_family_key)


def finding_group_key(row):
    source = row["source"]
    raw = row.get("raw") or {}
    if source == "engine_dims" and isinstance(raw, dict):
        family = raw.get("family") or (raw.get("target") or {}).get("family") or "other"
        direction = raw.get("direction") or (raw.get("target") or {}).get("direction") or "review"
        return (source, family, direction)
    if source == "sentence_rules":
        return (source, str(row.get("key", "unknown")).split(":", 1)[0], "rule")
    if source in ("structure", "quick_scan"):
        return (source, str(row.get("key", "unknown")).split(":", 1)[0], "finding")
    return (source, row.get("kind", "style"), "finding")


def coherent_batch(ledger):
    """Choose the least-served source, then its least-served coherent group."""
    by_source = defaultdict(list)
    for row in ledger.unresolved():
        by_source[row["source"]].append(row)
    if not by_source:
        return []
    source_rows = min(by_source.values(), key=_family_key)
    groups = defaultdict(list)
    for row in source_rows:
        groups[finding_group_key(row)].append(row)
    return min(groups.values(), key=_family_key)


def present_findings(rows):
    """Group correlated evidence for the prompt without merging ledger entries."""
    if not rows:
        return []
    source = rows[0]["source"]
    if source in ("sentence_rules", "structure", "quick_scan", "critic_factual",
                  "critic_clarity", "critic_style"):
        return [{"member_ids": [r["id"]], "source": source, "kind": r.get("kind"),
                 "instruction": r.get("text"), "evidence_strength": r.get("evidence_strength")}
                for r in rows]
    groups = defaultdict(list)
    for row in rows:
        raw = row.get("raw") or {}
        if source == "engine_dims" and isinstance(raw, dict):
            family = raw.get("family") or (raw.get("target") or {}).get("family") or "other"
            direction = raw.get("direction") or (raw.get("target") or {}).get("direction") or "review"
            key = (family, direction)
        else:
            key = (row.get("kind", "style"), "review")
        groups[key].append(row)
    out = []
    for (family, direction), members in sorted(groups.items()):
        out.append({"member_ids": [r["id"] for r in members], "source": source,
                    "family": family, "direction": direction,
                    "instructions": [r.get("text") for r in members],
                    "evidence_strength": max(r.get("evidence_strength", 0) for r in members)})
    return out


def _add(out, source, key, text, kind="style", evidence=1.0, anchor=None, raw=None,
         status="unresolved", reason=None):
    out.append({"source": source, "key": str(key), "text": str(text), "kind": kind,
                "evidence_strength": float(evidence), "anchor": anchor, "raw": raw,
                "status": status, "disposition_reason": reason})


# Function words and discourse glue are never the paper's distinctive vocabulary, so a
# high recurrence of these does not make a term technical. Kept small and explicit so
# the paper-vocabulary set is the paper's content terms, not its connective tissue.
_FUNCTION_WORDS = frozenset("""
a an the this that these those it its they them their we our us you your i he she his her
and or but nor so yet for of to in on at by with from as into than then thus hence also
is are was were be been being am do does did has have had can could may might must shall
should will would not no yes if while when where which who whom whose what how why because
although though however therefore moreover furthermore whereas via per each any all some
more most less least very much many few one two three such same other another between
among within without about above below over under again more most here there
""".split())


def paper_vocabulary(whole_paper, min_occurrences=3, min_len=3):
    """Terms attested across the whole paper: its own recurring content vocabulary.

    A term that appears at least ``min_occurrences`` times across the complete paper
    and is not a function word is treated as the paper's technical vocabulary. This is
    the real replacement for an earlier defect where paper vocabulary was always
    empty, so every assistant-leaning technical term was flagged for replacement.
    """
    counts = Counter(w for w in words(whole_paper) if len(w) >= min_len and w not in _FUNCTION_WORDS)
    return frozenset(w for w, c in counts.items() if c >= min_occurrences)


def annotate_paper_vocabulary(findings, paper_terms):
    """Mark vocabulary and word-list findings whose term is the paper's own vocabulary.

    The finding is NOT dropped (no-drop rule) and its id-bearing fields (source, key,
    anchor) are unchanged (stable-id rule). Only a ``paper_vocabulary`` flag and a
    preservation note are added, so the actor preserves a genuine technical term
    instead of swapping it for a synonym.
    """
    terms = paper_terms or frozenset()
    for f in findings:
        if f.get("source") in ("vocabulary_contrast", "word_lists"):
            term = (f.get("key") or "").lower()
            if term in terms:
                f["paper_vocabulary"] = True
                f["text"] = (f["text"] + " NOTE: '%s' is attested throughout this paper and is the "
                             "paper's own technical vocabulary. Preserve it; replace it only with a "
                             "verified pre-2023 alternative that keeps the exact technical meaning, and "
                             "never swap a genuine technical term for a looser synonym." % term)
    return findings


def words(text):
    """Lowercased alphabetic tokens, shared with the artifacts tokenizer semantics."""
    import re as _re
    return [w.lower() for w in _re.findall(r"[A-Za-z][A-Za-z'\-]*", text or "")]


# Cue phrases that identify a paragraph's section. quick_scan tunes finding severity
# by section (limitations/discussion are caveat-home; abstract/results escalate
# hedges), so using the real section instead of a blanket "introduction" changes which
# findings fire and how severe they are. Ordered by specificity; first match wins.
_SECTION_CUES = [
    ("limitations", ("limitation", "we do not", "does not generalize", "fails to", "a key limitation")),
    ("conclusion", ("in conclusion", "we conclude", "in summary", "future work")),
    ("related_work", ("related work", "prior work", "previous work", "existing approaches")),
    ("theory", ("theorem", "lemma", "we prove", "proof of", "proposition ")),
    ("results", ("we report", "results show", "outperforms", "we observe that", "accuracy of")),
    ("discussion", ("we discuss", "this suggests that", "we interpret", "these findings")),
    ("method", ("we propose", "our method", "our approach", "we introduce", "our model", "we design")),
    ("experiments", ("we evaluate", "experimental setup", "we train on", "the dataset", "baselines")),
]

_SECTION_ROLE = {
    "introduction": "background", "abstract": "background", "related_work": "background",
    "method": "approach", "experiments": "method", "results": "result",
    "discussion": "implication", "limitations": "limitation", "conclusion": "implication",
    "theory": "claim", "unknown": "body",
}


def infer_section(text, paragraph_index=0, whole_paper=None):
    """Infer (section, rhetorical_role, basis) from cues and position.

    A non-first paragraph with no cue is 'unknown' (neutral), NOT 'introduction':
    that blanket assumption was an earlier defect. Only the first paragraph with no
    cue defaults to 'introduction'.
    """
    low = " ".join((text or "").lower().split())
    for label, cues in _SECTION_CUES:
        for cue in cues:
            if cue in low:
                return label, _SECTION_ROLE[label], "cue:'%s'" % cue
    if paragraph_index == 0:
        return "introduction", _SECTION_ROLE["introduction"], "position:first-paragraph"
    return "unknown", _SECTION_ROLE["unknown"], "position:non-first-no-cue"


def resolve_section(section, text, paragraph_index=0, whole_paper=None):
    """Use the caller's section when given, otherwise infer it. Never blanket-introduction."""
    if section is not None:
        return section, _SECTION_ROLE.get(section, "body"), "caller"
    return infer_section(text, paragraph_index, whole_paper)


def collect_artifact_findings(text, context, artifacts):
    """Turn every artifact's surfaced findings into ledger rows, discarding none.

    This is the upstream-artifact evidence path. It applies NO top-k and NO fire_z
    filter: it never calls the base ``Artifact.targets`` (which would top-k at k=2 and
    break below fire_z). Every finding the artifact's ``score`` surfaces becomes a row,
    as an edit target when one is available or as an author_review row with a recorded
    reason when no safe target exists. An artifact that raises is recorded as an
    author_review row, not dropped. So no applicable evidence is silently erased.
    """
    rows = []
    for name, artifact in artifacts.items():
        try:
            score = artifact.score(text, context)
        except Exception as exc:
            _add(rows, name, "artifact_error", "%s failed: %s" % (name, exc), "style", 0,
                 anchor="artifact", status="author_review", reason="artifact execution failed")
            continue
        for f in score.get("findings", []):
            key = str(f.get("key", f.get("term", f.get("span", "finding"))))
            try:
                target = artifact.target_for(f, text, context)
            except Exception as exc:
                target = None
                reason = "target generation failed: %s" % exc
            else:
                reason = "artifact reported a measurement but no safe edit target" if target is None else None
            if target is None:
                _add(rows, name, key, "%s: %s" % (name, json.dumps(f, ensure_ascii=False)),
                     "style", abs(float(f.get("z", 0))), anchor="artifact:%s" % key, raw=f,
                     status="author_review", reason=reason)
            else:
                _add(rows, name, key, target.get("text", json.dumps(f, ensure_ascii=False)),
                     "discourse" if "discourse" in name else "style",
                     abs(float(f.get("z", target.get("priority", 0)))),
                     anchor="artifact:%s" % key, raw={"finding": f, "target": target})
    return rows


def collect_all_findings(text, analyzer, paper_id, paragraph_index, section=None,
                         reference=None, register=None, artifacts=None, context=None,
                         paper_terms=None):
    """Collect every available native and artifact finding without top-k cuts."""
    context = context or {}
    section, rhetorical_role, section_basis = resolve_section(section, text, paragraph_index)
    context.setdefault("analyzer", analyzer)
    context.setdefault("section", section)
    analysis = nr.analyze_passage(text, analyzer, mode="strengthened", section=section)
    analysis["section"] = section
    analysis["rhetorical_role"] = rhetorical_role
    analysis["section_basis"] = section_basis
    out = []
    for f in analysis.get("sentence_findings", []):
        _add(out, "sentence_rules", f.get("rule", "unknown"),
             "[%s] %s Span: %s. Remedy: %s" %
             (f.get("rule"), f.get("why", f.get("cause")), f.get("span"), f.get("fix")),
             "clarity", f.get("severity", 1), anchor="sentence:%s" % f.get("sentence"), raw=f)
    for i, f in enumerate(analysis.get("structure_findings", [])):
        _add(out, "structure", "%s:%s" % (f.get("category"), f.get("pattern")),
             "%s Span: %s. %s" % (f.get("pattern"), f.get("span"), f.get("note")),
             "discourse", 1, anchor="structure:%d" % i, raw=f)
    for i, f in enumerate(analysis.get("scan") or []):
        _add(out, "quick_scan", "%s:%s" % (f.get("category"), f.get("pattern")),
             "%s Span: %s. %s" % (f.get("category"), f.get("span"), f.get("note")),
             "clarity", 1, anchor="scan:%d" % i, raw=f)
    for term, lists in (analysis.get("word_hits") or {}).items():
        _add(out, "word_lists", term,
             "Corpus-marked term '%s'. Evidence sources: %s. Review it in context and use an attested alternative only if the meaning fits." %
             (term, ", ".join(lists)), "style", 1 + 0.2 * len(lists), anchor="term:%s" % term)
    for f in analysis.get("vocab") or []:
        _add(out, "vocabulary_contrast", f["word"],
             "Assistant-leaning term '%s', TF-IDF %.2f, log-odds z %+.2f. Use attested human evidence and preserve its grammatical role." %
             (f["word"], f["tfidf"], f["logodds_z"]), "style", abs(f["logodds_z"]),
             anchor="vocab:%s" % f["word"], raw=f)
    if reference is not None and register is not None:
        targets, checked = nr.measurement_targets(analysis.get("features", {}),
                                                  analysis.get("words", len(text.split())),
                                                  reference, register, min_effect=0.0, min_dev=0.0)
        target_keys = {t["key"] for t in targets}
        for key, check in checked.items():
            if key in target_keys:
                t = next(x for x in targets if x["key"] == key)
                _add(out, "engine_dims", key,
                     "%s (%s) is %s, %+.2f human SD from the pre-2023 reference." %
                     (key, t["definition"], t["direction"], t["z"]), "processing",
                     abs(t["toward_model_sd"]), anchor="engine:%s" % key, raw=t)
            elif check.get("reason"):
                _add(out, "engine_dims", key, "Unavailable engine target: %s" % check["reason"],
                     "processing", 0, anchor="engine:%s" % key, raw=check,
                     status="inapplicable", reason=check["reason"])
    artifacts = artifacts if artifacts is not None else load_artifacts()
    out.extend(collect_artifact_findings(text, context, artifacts))
    out.extend(numeric_modifier_findings(text))
    annotate_paper_vocabulary(out, paper_terms)
    for row in out:
        row["id"] = stable_id(row["source"], row["key"], paper_id, paragraph_index, row.get("anchor"))
    dedup = {}
    for row in out:
        old = dedup.get(row["id"])
        if old is None or row["evidence_strength"] > old["evidence_strength"]:
            dedup[row["id"]] = row
    return analysis, sorted(dedup.values(), key=_priority)


def actor_prompt(whole_paper, original, current, previous_paragraph, next_paragraph,
                 active, resolved, queued, examples_block=None, plan_block=None):
    active_summary = present_findings(active)
    queued_by_source = defaultdict(int)
    for row in queued:
        queued_by_source[row.get("source", "unknown")] += 1
    queued_summary = {"count": len(queued), "by_source": dict(sorted(queued_by_source.items()))}
    resolved_summary = [{"id": row.get("id"), "source": row.get("source"),
                         "text": row.get("text"), "reason": row.get("disposition_reason")}
                        for row in resolved]
    examples_section = ""
    if examples_block:
        examples_section = ("\n\nATTESTED PRE-2023 HUMAN EXAMPLES (complete paragraphs from independent "
                            "papers; imitate their construction, never copy their content):\n%s" % examples_block)
    plan_section = ""
    if plan_block:
        plan_section = ("\n\nPARAGRAPH PLAN (grounded propositions with support spans, rhetorical roles, "
                        "discourse relations and target order). Reconstruct the paragraph to this plan: "
                        "state the propositions in the given target order, place each claim before its "
                        "evidence as the roles indicate, introduce a definition the first time its term is "
                        "used, and remove contribution scaffolding (for example 'in this paper we', 'our "
                        "contributions are', 'to this end'). Do not keep the original sentence order merely "
                        "to minimize edits.\n%s" % plan_block)
    return """<COMPLETE_PAPER>
%s
</COMPLETE_PAPER>

Rewrite one complete paragraph. The complete paper above is the factual authority.
Use it to add grounded definitions, antecedents and explanation. Rebuild sentence
organization and information order when warranted. Do not preserve the original
sentence skeleton merely to minimize edits.

Every ACTIVE FINDING must be addressed. RESOLVED FINDINGS must not regress. QUEUED
FINDINGS remain part of the task and will enter later calls. Return JSON with keys
paragraph and addressed_ids.

ORIGINAL PARAGRAPH:
%s

CURRENT BEST PARAGRAPH:
%s

PRECEDING PARAGRAPH:
%s

FOLLOWING PARAGRAPH:
%s

ACTIVE FINDINGS:
%s

RESOLVED FINDINGS:
%s

QUEUED FINDINGS:
%s%s%s
""" % (whole_paper, original, current, previous_paragraph, next_paragraph,
       json.dumps(active_summary, ensure_ascii=False), json.dumps(resolved_summary, ensure_ascii=False),
       json.dumps(queued_summary, ensure_ascii=False), examples_section, plan_section)


def critic_prompts(whole_paper, original, previous, candidate, active, examples_block=None):
    active_summary = present_findings(active)
    common = "<COMPLETE_PAPER>\n%s\n</COMPLETE_PAPER>\nORIGINAL:\n%s\nPREVIOUS:\n%s\nCANDIDATE:\n%s" % (
        whole_paper, original, previous, candidate)
    style_examples = ""
    if examples_block:
        style_examples = ("\nATTESTED PRE-2023 HUMAN EXAMPLES (complete paragraphs from independent papers; "
                          "judge the candidate's construction against these, not against invented snippets):\n%s\n"
                          % examples_block)
    return {
        "factual": "Check factual correctness against the complete paper. Grounded additions are allowed. Return JSON with decision, errors, grounded_additions and evidence." + common,
        "clarity": "Check whether a cold reader can identify every object, action, comparison, referent and nonstandard label. Return JSON with decision and findings." + common,
        "style": "Check movement toward attested pre-2023 academic construction. Evaluate discourse, processing difficulty, syntax, vocabulary, punctuation and rhythm. Return JSON with decision and findings." + style_examples + common,
        "closure": "Check every active finding below. Return findings, each with the exact finding id, status resolved, unresolved, regressed, inapplicable or author_review, and a concrete reason. Use inapplicable only when the measurement does not apply to this paragraph. Use author_review only when the paper does not provide enough information for a safe edit. ACTIVE:\n%s" % json.dumps(active_summary, ensure_ascii=False) + common,
    }


def completion_status(original, current, ledger, critics, direct_inspection=False):
    factual = critics.get("factual", {}).get("decision") in ("pass", "accurate")
    clarity = critics.get("clarity", {}).get("decision") == "pass"
    style = critics.get("style", {}).get("decision") == "pass"
    changed = " ".join(original.split()) != " ".join(current.split())
    complete = changed and factual and clarity and style and ledger.complete() and direct_inspection
    return {"complete": complete, "changed": changed, "factual_pass": factual,
            "clarity_pass": clarity, "style_pass": style, "ledger_complete": ledger.complete(),
            "direct_inspection": bool(direct_inspection),
            "status": "complete" if complete else "incomplete"}


def render_before_after(label, original, final):
    """Render a paragraph's before/after for direct reading in chat.

    Direct inspection is a hard completion gate (completion_status requires
    direct_inspection), and a maintainer requires the before/after prose shown in chat,
    not a file path. This produces that block for the delivery step.
    """
    orig = " ".join((original or "").split())
    fin = " ".join((final or "").split())
    changed = orig != fin
    return ("### %s\n\n**BEFORE (original):**\n\n%s\n\n**AFTER (rewrite):**\n\n%s\n\n"
            "_changed: %s; original words: %d; rewrite words: %d_"
            % (label, original or "(empty)", final or "(empty)", changed,
               len(orig.split()), len(fin.split())))


def parse_json_response(raw, required, repair_call=None):
    """Parse model JSON. A formatting failure is incomplete, never a no-op success."""
    def attempt(text):
        if isinstance(text, dict):
            data = text
        else:
            value = str(text or "").strip()
            if value.startswith("```"):
                value = value.split("\n", 1)[1].rsplit("```", 1)[0]
            try:
                data = json.loads(value)
            except Exception:
                start, end = value.find("{"), value.rfind("}")
                if start < 0 or end <= start:
                    return None
                try:
                    data = json.loads(value[start:end + 1])
                except Exception:
                    return None
        return data if all(k in data for k in required) else None
    parsed = attempt(raw)
    if parsed is not None:
        return {"status": "ok", "value": parsed, "format_repaired": False}
    if repair_call is None:
        return {"status": "incomplete_format", "value": None, "format_repaired": False}
    repaired = repair_call("Return the same answer as valid JSON only. Required keys: %s\nRAW ANSWER:\n%s" %
                           (", ".join(required), raw))
    parsed = attempt(repaired)
    return {"status": "ok" if parsed is not None else "incomplete_format",
            "value": parsed, "format_repaired": parsed is not None}


def run_actor_turn(actor_call, critic_calls, whole_paper, original, current,
                   previous_paragraph, next_paragraph, ledger, max_prompt_chars=None,
                   format_repair_call=None, scheduling="coherent",
                   examples_block=None, plan_block=None, call_ledger=None, models=None):
    """Run one actor batch and four independent critic roles.

    Provider errors and malformed output remain incomplete. They never return the
    source paragraph as a successful rewrite.

    ``examples_block`` (attested pre-2023 human examples) and ``plan_block`` (the
    grounded paragraph plan) are passed to the actor, and the examples are passed to
    the style critic. Both count against ``max_prompt_chars``: the finding batch is
    trimmed by the budget remaining after the two blocks, so adding examples or a
    plan can never silently drop a finding; it only moves findings to the queue.
    """
    overhead = len(examples_block or "") + len(plan_block or "")
    finding_budget = None if max_prompt_chars is None else max_prompt_chars - overhead
    if scheduling == "coherent":
        selected = coherent_batch(ledger)
        if not selected:
            return {"status": "no_pending_findings", "candidate": current, "critics": {}}
        active, _overflow = fit_to_budget(selected, finding_budget)
        active_ids = {row["id"] for row in active}
        queued = [row for row in ledger.unresolved() if row["id"] not in active_ids]
    elif scheduling == "family":
        selected = family_batch(ledger)
        if not selected:
            return {"status": "no_pending_findings", "candidate": current, "critics": {}}
        active, _overflow = fit_to_budget(selected, finding_budget)
        active_ids = {row["id"] for row in active}
        queued = [row for row in ledger.unresolved() if row["id"] not in active_ids]
    else:
        batches = ledger.batches(max_chars=finding_budget)
        if not batches:
            return {"status": "no_pending_findings", "candidate": current, "critics": {}}
        active = batches[0]
        queued = [f for batch in batches[1:] for f in batch]
    resolved = [r for r in ledger.rows.values() if r["status"] == "resolved"]
    ledger.mark_shown(active)
    _model = lambda purpose: (models or {}).get(purpose, purpose)
    pid, rnd = ledger.paper_id, ledger.round
    prompt = actor_prompt(whole_paper, original, current, previous_paragraph,
                          next_paragraph, active, resolved, queued,
                          examples_block=examples_block, plan_block=plan_block)
    try:
        response = actor_call(prompt)
    except Exception as exc:
        record_call(call_ledger, model=_model("actor"), purpose="actor",
                    paragraph_id=pid, round=rnd, outcome="incomplete_provider")
        return {"status": "incomplete_provider", "error": "%s: %s" %
                (type(exc).__name__, exc), "candidate": None, "critics": {},
                "active": active, "queued": queued}
    actor_usage = response.get("usage") if isinstance(response, dict) else None
    if isinstance(response, dict) and response.get("error"):
        record_call(call_ledger, model=_model("actor"), purpose="actor", paragraph_id=pid,
                    round=rnd, outcome="incomplete_provider", usage=actor_usage)
        return {"status": "incomplete_provider", "error": response["error"],
                "candidate": None, "critics": {}, "active": active, "queued": queued}
    record_call(call_ledger, model=_model("actor"), purpose="actor", paragraph_id=pid,
                round=rnd, outcome="returned", usage=actor_usage)
    raw = response.get("text") if isinstance(response, dict) else response
    parsed = parse_json_response(raw, ("paragraph", "addressed_ids"), format_repair_call)
    if parsed["status"] != "ok":
        return {"status": parsed["status"], "candidate": None, "critics": {},
                "active": active, "queued": queued}
    candidate = str(parsed["value"]["paragraph"]).strip()
    if not candidate:
        return {"status": "incomplete_empty", "candidate": None, "critics": {},
                "active": active, "queued": queued}
    prompts = critic_prompts(whole_paper, original, current, candidate, active,
                             examples_block=examples_block)
    critics = {}
    for role in ("factual", "clarity", "style", "closure"):
        fn = critic_calls.get(role)
        if fn is None:
            critics[role] = {"decision": "missing", "findings": []}
            continue
        try:
            result = fn(prompts[role])
        except Exception as exc:
            record_call(call_ledger, model=_model(role), purpose=role, paragraph_id=pid,
                        round=rnd, outcome="error")
            critics[role] = {"decision": "error", "error": "%s: %s" %
                             (type(exc).__name__, exc), "findings": []}
            continue
        critic_usage = result.get("usage") if isinstance(result, dict) else None
        raw_result = result.get("text") if isinstance(result, dict) and "text" in result else result
        required = ("findings",) if role != "factual" else ("decision",)
        value = parse_json_response(raw_result, required, format_repair_call)
        critics[role] = value["value"] if value["status"] == "ok" else {
            "decision": value["status"], "findings": []}
        record_call(call_ledger, model=_model(role), purpose=role, paragraph_id=pid,
                    round=rnd, outcome=str(critics[role].get("decision", "parsed")),
                    usage=critic_usage)
    if any(critics[r].get("decision") in ("error", "missing", "incomplete_format")
           for r in critics):
        return {"status": "incomplete_critic", "candidate": candidate,
                "critics": critics, "active": active, "queued": queued}
    return {"status": "reviewed", "candidate": candidate, "critics": critics,
            "active": active, "queued": queued,
            "addressed_ids": parsed["value"].get("addressed_ids", []),
            "format_repaired": parsed["format_repaired"]}
