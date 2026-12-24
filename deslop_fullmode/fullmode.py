"""EXPERIMENTAL per-finding closure loop (opt-in via --experimental-closure-loop).

The shipped default is deslop_fullmode.bounded. This module is kept only for comparison.


The default path analyzes the whole document, retains every stable finding ID, creates
one grounded paragraph plan, retrieves complete pre-2023 human examples, and builds
three independent rewrites. Each rewrite uses lossless prompt-sized batches until every
finding is resolved or deterministically inapplicable. Every accepted round passes the
preservation contract, two factual reviews, clarity, style, two closure reviews and exact
remeasurement. The final detector-free selector compares all complete candidates with
the source. An incomplete variant never masquerades as a successful source fallback.
"""
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import hashlib
import json
import os
import re
import threading
import time

from deslopper import example_retrieval as examples
from deslopper import paragraph_loop as pl
from deslopper import paragraph_plan
from deslopper import paragraph_runtime
from deslopper import preservation_contract
from deslopper.call_ledger import CallLedger, record_call
from deslopper.candidate_selector import Candidate, comparative_prompt, select_candidate

from . import analysis as an

N_VARIANTS = 3
DEFAULT_BATCH_CHARS = 30000
FINAL = {"resolved", "inapplicable"}
PENDING = {"unresolved", "regressed", "queued", "active", "author_review", None}
PASS = {"pass", "accurate", "accept", "approve", "approved", "preserved",
        "meaning_preserved", "movement_toward_attested", "human_leaning",
        "movement_toward_human", "move_toward_human", "improved"}

ORDERING = [
    {"layer": "scientific_contract", "instruction": "Protect every claim, number, citation, qualifier, negation, condition, attribution, equation, technical term and result direction. Use no em dash, en dash or spaced dash construction."},
    {"layer": "lexical_and_phrase_realization", "instruction": "Resolve concrete lexical, TF-IDF, era, n-gram, collocation, vocabulary and function-word findings without synonym-only polishing."},
    {"layer": "sentence_construction_and_rhythm", "instruction": "Resolve sentence construction, processing difficulty, openings, mood, punctuation and rhythm findings."},
    {"layer": "subject_progression", "instruction": "Improve given-to-new flow, subject progression and coreference while keeping referents explicit."},
    {"layer": "discourse_and_cohesion", "instruction": "Resolve RST, PDTB, connective, cohesion and paragraph-relation findings."},
    {"layer": "grounded_clarification", "instruction": "Clarify only with propositions supported by exact spans of the complete paper."},
    {"layer": "argument_architecture", "instruction": "Realize the validated paragraph plan, including claim, evidence, support and contrast relations."},
    {"layer": "complete_audit", "instruction": "Check every shown finding ID and preserve all resolved findings before returning the paragraph."},
]
ORDERING_EVIDENCE = "minimal-realization order"


class FullModeIncomplete(RuntimeError):
    """Raised when strict full mode cannot execute every required component."""


def _sha(text):
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _norm_decision(value):
    return str(value or "").strip().lower()



def _dash_free(text):
    return "\u2014" not in text and "\u2013" not in text and not re.search(r"\s-\s", text)

def ordering_block():
    lines = ["EVIDENCE-BACKED EDIT ORDER (apply every layer in this order):"]
    for i, row in enumerate(ORDERING, 1):
        lines.append("%d. %s: %s" % (i, row["layer"], row["instruction"]))
    lines.append("Aggregate measurements may corroborate a concrete edit but cannot command a standalone edit.")
    return "\n".join(lines)


def _call(provider, call_ledger, prompt, purpose, paragraph_id, round_index,
          variant_index, seed):
    """Call one provider with bounded transient retries and durable attempt records."""
    transient = ("throttl", "too many requests", "service unavailable", "timeout",
                 "timed out", "connection", "expired", "modelnotready",
                 "internalserver", "temporarily unavailable")
    response = None
    for attempt in range(3):
        try:
            response = provider.complete(prompt, variant_index=variant_index,
                                         seed=seed + attempt)
            break
        except Exception as exc:
            message = "%s: %s" % (type(exc).__name__, exc)
            retryable = any(term in message.lower() for term in transient)
            record_call(call_ledger, model=provider.model_id(), purpose=purpose,
                        paragraph_id=paragraph_id, round=round_index,
                        outcome="provider_error_retryable" if retryable else "provider_error")
            if not retryable or attempt == 2:
                return None, message
            time.sleep(2 ** attempt)
    if not isinstance(response, dict) or "text" not in response:
        record_call(call_ledger, model=provider.model_id(), purpose=purpose,
                    paragraph_id=paragraph_id, round=round_index,
                    outcome="invalid_provider_response")
        return None, "provider returned no text field"
    record_call(call_ledger, model=provider.model_id(), purpose=purpose,
                paragraph_id=paragraph_id, round=round_index,
                outcome="returned", usage=response.get("usage"),
                cost_usd=response.get("cost_usd"))
    return response.get("text", ""), None


def _parse(raw, required):
    parsed = pl.parse_json_response(raw, tuple(required))
    return parsed.get("value") if parsed.get("status") == "ok" else None


def _json_value(raw):
    if isinstance(raw, (dict, list)):
        return raw
    text = str(raw or "").strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.I | re.S)
    if fenced:
        text = fenced.group(1).strip()
    elif text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        return json.loads(text)
    except Exception:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except Exception:
                return None
    return None


def _closure_value(raw):
    """Extract closure rows from common nested schemas without weakening ID coverage."""
    value = _json_value(raw)
    found = []
    aliases = {"closed": "resolved", "fixed": "resolved", "met": "resolved",
               "not_applicable": "inapplicable", "not applicable": "inapplicable",
               "open": "unresolved", "pending": "unresolved"}
    def walk(node, inherited_id=None):
        if isinstance(node, dict):
            fid = node.get("id") or node.get("finding_id") or inherited_id
            status = node.get("status") or node.get("verdict") or node.get("decision")
            if isinstance(fid, str) and isinstance(status, str):
                normalized = aliases.get(status.strip().lower(), status.strip().lower())
                if normalized in {"resolved", "unresolved", "regressed", "inapplicable", "author_review"}:
                    found.append({"id": fid, "status": normalized,
                                  "reason": node.get("reason") or node.get("evidence") or "closure reviewer disposition"})
            for key, child in node.items():
                child_id = key if isinstance(key, str) and ":" in key else None
                walk(child, child_id)
        elif isinstance(node, list):
            for child in node:
                walk(child, inherited_id)
    walk(value)
    by_id = {}
    for item in found:
        by_id[item["id"]] = item
    return {"decision": "pass", "findings": list(by_id.values())} if by_id else None


def _plan_prompt(document, paragraph):
    return """Build a grounded plan for one paragraph of an academic machine-learning paper.
The complete paper is the factual authority. List every proposition in the paragraph, its
rhetorical role, its discourse relation to the prior proposition, and one or more exact
support spans copied verbatim from the complete paper. You may reorder propositions for
clearer argument flow, but you may not drop or invent one.

Allowed roles: %s
Allowed relations: %s

COMPLETE PAPER:
%s

PARAGRAPH:
%s

Return JSON only:
{"propositions":[{"id":"p1","text":"plain proposition","role":"claim","relation_to_prev":"none","support_spans":["exact paper span"]}],"target_order":["p1"],"framing_notes":""}
""" % (", ".join(sorted(paragraph_plan.RHETORICAL_ROLES)),
       ", ".join(sorted(paragraph_plan.DISCOURSE_RELATIONS)), document, paragraph)


def _prepare_plan(document, paragraph, provider, call_ledger, paragraph_id):
    prompt = _plan_prompt(document, paragraph)
    errors = []
    for attempt in range(2):
        purpose = "paragraph_plan" if attempt == 0 else "paragraph_plan_repair"
        raw, err = _call(provider, call_ledger, prompt, purpose, paragraph_id,
                         -1, -1, 7000 + attempt)
        if err:
            return None, err
        plan = _parse(raw, ("propositions", "target_order"))
        if plan is not None:
            try:
                paragraph_plan.validate_plan(document, plan)
                return plan, None
            except Exception as exc:
                errors.append("%s: %s" % (type(exc).__name__, exc))
        else:
            errors.append("invalid plan JSON")
        prompt = ("Repair the following plan. Return valid JSON only. Every support span must be "
                  "copied verbatim from the complete paper. The target order must contain every "
                  "proposition id exactly once.\n\n" + prompt + "\n\nINVALID RESPONSE:\n" + str(raw))
    return None, "; ".join(errors)


def _load_examples(path, field=None):
    if not path:
        raise FullModeIncomplete(
            "full mode requires a pre-2023 human reference corpus; pass --reference-corpus")
    corpus = examples.ExampleCorpus.load(path)
    role_cues = {
        "abstract": ("we", "results", "show", "find"),
        "introduction": ("problem", "however", "existing", "we"),
        "related_work": ("previous", "prior", "proposed", "approach"),
        "method": ("we", "method", "model", "algorithm", "training"),
        "results": ("results", "accuracy", "performance", "table", "figure"),
        "discussion": ("suggest", "indicate", "limitation", "implication"),
        "limitations": ("limitation", "however", "may", "future"),
        "conclusion": ("we", "show", "results", "future"),
    }
    cues = role_cues.get(str(field or "").lower())
    probe = None
    if cues:
        def probe(text):
            low = " " + text.lower() + " "
            return sum(low.count(" " + cue + " ") for cue in cues) + min(len(text.split()), 240) / 1000.0
    rows = corpus.retrieve(field=None, probe=probe, k_papers=3, per_paper=1)
    if not examples.is_sufficient(rows, k_papers=3):
        rows = corpus.retrieve(field=None, k_papers=3, per_paper=1)
    if not examples.is_sufficient(rows, k_papers=3):
        raise FullModeIncomplete(
            "the reference corpus did not yield complete paragraphs from three distinct pre-2023 papers")
    return rows, examples.render_examples(rows)


def _pending(rows):
    return [r for r in rows.values() if r.get("status") in PENDING]


def _balanced_batch(rows, max_chars):
    """Select a lossless source-family round-robin batch bounded only by prompt size."""
    by_source = defaultdict(deque)
    for row in sorted(rows, key=lambda r: (int(r.get("attempts", 0)), r.get("source", ""), r["id"])):
        by_source[row.get("source", "unknown")].append(row)
    ordered = sorted(by_source)
    flat = []
    while any(by_source.values()):
        for source in ordered:
            if by_source[source]:
                flat.append(by_source[source].popleft())
    chosen, size = [], 0
    for row in flat:
        n = len(json.dumps(row, ensure_ascii=False, default=str))
        if chosen and size + n > max_chars:
            break
        chosen.append(row)
        size += n
    return chosen


def _review_initial_inapplicable(document, paragraph, rows, provider, review_providers,
                                  call_ledger, paragraph_id, checkpoint,
                                  max_batch_chars):
    """Require two independent reviewers for every inapplicable disposition."""
    source_hash = _sha(paragraph)
    ids = sorted(row["id"] for row in rows if row.get("status") == "inapplicable")
    decisions = {}
    if os.path.exists(checkpoint):
        with open(checkpoint, encoding="utf-8") as handle:
            saved = json.load(handle)
        if saved.get("source_sha256") == source_hash and saved.get("ids") == ids:
            decisions = dict(saved.get("decisions", {}))
            by_id = {row["id"]: row for row in rows}
            for fid, decision in decisions.items():
                if fid in by_id:
                    by_id[fid]["status"] = decision["status"]
                    by_id[fid]["disposition_reason"] = decision["reason"]
                    by_id[fid]["applicability_reviews"] = decision["reviews"]
            if saved.get("complete"):
                return rows
    pending = [row for row in rows
               if row.get("status") == "inapplicable" and row["id"] not in decisions]
    batch_index = 0
    while pending:
        batch = _balanced_batch(pending, max_batch_chars)
        batch_ids = {row["id"] for row in batch}
        payload = [{"id": row["id"], "source": row.get("source"),
                    "text": row.get("text"), "evidence": row.get("raw"),
                    "proposed_reason": row.get("disposition_reason")}
                   for row in batch]
        prompt = """Review whether each finding is genuinely inapplicable as a standalone edit.
Aggregate measurements can corroborate a concrete edit but cannot command one. Use actionable only
when this paragraph has a safe concrete edit supported by the finding. Decide every exact ID.
Do not rely on another review. Return JSON only:
{"findings":[{"id":"exact id","status":"inapplicable|actionable","reason":"specific evidence"}]}

COMPLETE PAPER:
%s

PARAGRAPH:
%s

FINDINGS:
%s
""" % (document, paragraph, json.dumps(payload, ensure_ascii=False, default=str))
        maps = []
        for judge in (1, 2):
            purpose = "applicability_review_%d" % judge
            call_provider = (review_providers or {}).get(purpose, provider)
            raw, error = _call(call_provider, call_ledger, prompt, purpose,
                               paragraph_id, -1000 - batch_index, -1,
                               60000 + batch_index * 10 + judge)
            value = None if error else _parse(raw, ("findings",))
            if value is None:
                raise FullModeIncomplete("%s failed: %s" %
                                         (purpose, error or "invalid JSON"))
            review_map = {}
            for item in value.get("findings", []):
                if isinstance(item, dict) and item.get("id") in batch_ids:
                    review_map[item["id"]] = item
            missing = batch_ids - set(review_map)
            if missing:
                raise FullModeIncomplete("%s omitted applicability IDs: %s" %
                                         (purpose, ", ".join(sorted(missing))))
            maps.append(review_map)
        for row in batch:
            fid = row["id"]
            pair = [maps[0][fid], maps[1][fid]]
            statuses = [str(item.get("status", "")).lower() for item in pair]
            if statuses == ["inapplicable", "inapplicable"]:
                status = "inapplicable"
                reason = "two independent reviewers agreed: %s; %s" % (
                    pair[0].get("reason", "inapplicable"),
                    pair[1].get("reason", "inapplicable"))
            else:
                status = "unresolved"
                reason = "applicability reviewers did not both agree on inapplicable"
            row["status"] = status
            row["disposition_reason"] = reason
            row["applicability_reviews"] = pair
            decisions[fid] = {"status": status, "reason": reason, "reviews": pair}
        pending = [row for row in pending if row["id"] not in batch_ids]
        _save(checkpoint, {"source_sha256": source_hash, "ids": ids,
                           "decisions": decisions, "complete": False})
        batch_index += 1
    _save(checkpoint, {"source_sha256": source_hash, "ids": ids,
                       "decisions": decisions, "complete": True})
    return rows


def _closure_map(value):
    out = {}
    for item in (value or {}).get("findings", []):
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            out[item["id"]] = item
    return out


def _critic_pass(value):
    decision = _norm_decision((value or {}).get("decision"))
    if decision in PASS:
        return True
    return decision.startswith(("movement_toward_", "move_toward_", "improvement_toward_"))


def _review_candidate(provider, call_ledger, document, original, previous, candidate,
                      active, examples_block, paragraph_id, round_index, variant_index,
                      review_providers=None):
    prompts = pl.critic_prompts(document, original, previous, candidate, active,
                                examples_block=examples_block)
    reviews = {"factual": [], "closure": []}
    specs = [
        ("factual", "factual_review_1", ("decision",)),
        ("factual", "factual_review_2", ("decision",)),
        ("clarity", "clarity", ("decision", "findings")),
        ("style", "style", ("decision", "findings")),
        ("closure", "closure_review_1", ("findings",)),
        ("closure", "closure_review_2", ("findings",)),
    ]
    review_providers = review_providers or {}
    for offset, (role, purpose, required) in enumerate(specs):
        review_prompt = prompts[role]
        if purpose == "factual_review_2":
            review_prompt += ("\n\nINDEPENDENT SECOND REVIEW: focus on sign, scope, quantifiers, conditions, "
                              "attribution, causal direction, equations, numbers and result direction. "
                              "Do not rely on another reviewer's judgment.")
        elif purpose == "closure_review_2":
            review_prompt += ("\n\nINDEPENDENT SECOND CLOSURE REVIEW: challenge each proposed disposition. "
                              "Mark a finding resolved or inapplicable only from the candidate and evidence.")
        call_provider = review_providers.get(purpose, provider)
        raw, err = _call(call_provider, call_ledger, review_prompt, purpose, paragraph_id,
                         round_index, variant_index,
                         10000 + variant_index * 1000 + round_index * 20 + offset)
        raw_result = raw
        if role == "closure":
            value = None if err else _closure_value(raw_result)
        else:
            value = None if err else _parse(raw_result, required)
        if value is None:
            value = {"decision": "error", "findings": [],
                     "error": err or "invalid critic JSON",
                     "raw_response": str(raw_result or "")[:20000]}
        if role in ("factual", "closure"):
            reviews[role].append(value)
        else:
            reviews[role] = value
    return reviews


def _apply_round(rows, active, new_rows, reviews):
    """Apply dispositions only when exact remeasurement and critics agree."""
    new_by_id = {r["id"]: dict(r) for r in new_rows}
    closure = [_closure_map(v) for v in reviews["closure"]]
    active_ids = {r["id"] for r in active}
    regressions = []
    unresolved = []
    for row in active:
        fid = row["id"]
        decisions = [m.get(fid, {}).get("status") for m in closure]
        reasons = [m.get(fid, {}).get("reason") for m in closure]
        if decisions == ["inapplicable", "inapplicable"]:
            rows[fid]["status"] = "inapplicable"
            rows[fid]["disposition_reason"] = "; ".join(str(x) for x in reasons if x)
        elif decisions == ["resolved", "resolved"] and fid not in new_by_id:
            rows[fid]["status"] = "resolved"
            rows[fid]["disposition_reason"] = "absent on exact remeasurement and resolved by two closure reviews"
        else:
            rows[fid]["status"] = "unresolved"
            rows[fid]["disposition_reason"] = "closure and exact remeasurement did not jointly close the finding"
            unresolved.append(fid)
    for fid, fresh in new_by_id.items():
        if fid in active_ids:
            continue
        if fid not in rows:
            if fresh.get("source") in {"engine_dims", "function_word_delta"}:
                fresh["status"] = "inapplicable"
                fresh["disposition_reason"] = (
                    "aggregate measurement retained as corroborating evidence; it cannot command a standalone edit")
                fresh.setdefault("attempts", 0)
                fresh.setdefault("shown_calls", [])
                rows[fid] = fresh
                continue
            fresh["status"] = "regressed"
            fresh.setdefault("attempts", 0)
            fresh.setdefault("shown_calls", [])
            rows[fid] = fresh
            regressions.append(fid)
        elif rows[fid].get("status") == "resolved":
            rows[fid].update(fresh)
            rows[fid]["status"] = "regressed"
            regressions.append(fid)
        elif rows[fid].get("status") == "inapplicable":
            reason = rows[fid].get("disposition_reason")
            rows[fid].update(fresh)
            rows[fid]["status"] = "inapplicable"
            rows[fid]["disposition_reason"] = reason
    return unresolved, regressions


def _variant_state(path, source, initial_rows):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            state = json.load(fh)
        if state.get("source_sha256") == _sha(source):
            initial_by_id = {row["id"]: row for row in initial_rows}
            for fid, row in state.get("rows", {}).items():
                incoming = initial_by_id.get(fid)
                if incoming and incoming.get("applicability_reviews"):
                    row["status"] = incoming["status"]
                    row["disposition_reason"] = incoming.get("disposition_reason")
                    row["applicability_reviews"] = incoming["applicability_reviews"]
            return state
    rows = {}
    for row in initial_rows:
        row_copy = dict(row)
        row_copy.setdefault("attempts", 0)
        row_copy.setdefault("shown_calls", [])
        rows[row_copy["id"]] = row_copy
    return {"source_sha256": _sha(source), "current": source, "rows": rows,
            "round": 0, "status": "running", "rounds": []}


def _restore_rejected_rows(rows, before, active_ids, preserve_exposure):
    evidence = {}
    if preserve_exposure:
        for fid in active_ids:
            evidence[fid] = {
                "attempts": rows.get(fid, {}).get("attempts", 0),
                "shown_calls": copy.deepcopy(rows.get(fid, {}).get("shown_calls", [])),
            }
    rows.clear()
    rows.update(copy.deepcopy(before))
    for fid, values in evidence.items():
        if fid in rows:
            rows[fid]["attempts"] = values["attempts"]
            rows[fid]["shown_calls"] = values["shown_calls"]


def _save(path, value):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(value, fh, ensure_ascii=False, indent=2, default=sorted)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _run_variant(document, paragraphs, pi, initial_rows, provider, call_ledger,
                 paper_id, analyzer_kit, variant_index, checkpoint, plan_block,
                 examples_block, max_batch_chars, review_providers=None, section=None,
                 analyzer_lock=None):
    source = paragraphs[pi]
    paragraph_id = "%s:p%d:v%d" % (paper_id, pi, variant_index)
    state = _variant_state(checkpoint, source, initial_rows)
    if state.get("status") == "complete":
        return state
    rows = state["rows"]
    rows_before = copy.deepcopy(rows)
    pending = _pending(rows)
    if not pending:
        state["status"] = "complete"
        _save(checkpoint, state)
        return state
    active = _balanced_batch(pending, max_batch_chars)
    active_ids = {r["id"] for r in active}
    queued = [r for r in pending if r["id"] not in active_ids]
    resolved = [r for r in rows.values() if r.get("status") in FINAL]
    for row in active:
        rows[row["id"]]["status"] = "active"
        rows[row["id"]]["attempts"] = int(rows[row["id"]].get("attempts", 0)) + 1
    prev_p = paragraphs[pi - 1] if pi > 0 else ""
    next_p = paragraphs[pi + 1] if pi + 1 < len(paragraphs) else ""
    protected = preservation_contract.protected_spans(
        source, preservation_contract.load_rules())
    protected_block = ("PROTECTED SCIENTIFIC SPANS (preserve exactly):\n" +
                       json.dumps(protected, ensure_ascii=False))
    prompt = ordering_block() + "\n\n" + protected_block + "\n\n" + pl.actor_prompt(
        document, source, state["current"], prev_p, next_p, active, resolved, queued,
        examples_block=examples_block, plan_block=plan_block)
    round_index = int(state.get("round", 0))
    raw, error = _call(provider, call_ledger, prompt, "actor", paragraph_id,
                       round_index, variant_index,
                       1000 + variant_index * 100000 + round_index)
    record = {"round": round_index, "active_ids": sorted(active_ids),
              "queued_count": len(queued), "prompt_sha256": _sha(prompt),
              "actor_call_recorded": True}
    if error:
        record.update(status="provider_error", error=error)
        _restore_rejected_rows(rows, rows_before, active_ids, preserve_exposure=False)
        state["rounds"].append(record)
        state["status"] = "incomplete"
        state["round"] = round_index + 1
        _save(checkpoint, state)
        return state
    for row in active:
        rows[row["id"]].setdefault("shown_calls", []).append(
            {"round": round_index, "prompt_sha256": record["prompt_sha256"]})
    parsed = _parse(raw, ("paragraph", "addressed_ids"))
    if not parsed or not str(parsed.get("paragraph", "")).strip():
        record.update(status="incomplete_format", raw_sha256=_sha(raw))
        _restore_rejected_rows(rows, rows_before, active_ids, preserve_exposure=True)
        state["rounds"].append(record)
        state["status"] = "incomplete"
        state["round"] = round_index + 1
        _save(checkpoint, state)
        return state
    candidate = str(parsed["paragraph"]).strip()
    gate = preservation_contract.check(source, candidate)
    reviews = _review_candidate(provider, call_ledger, document, source,
                                state["current"], candidate, active, examples_block,
                                paragraph_id, round_index, variant_index,
                                review_providers=review_providers)
    repair_attempted = False
    repair_error = None
    initial_factual_pass = (len(reviews["factual"]) == 2
                            and all(_critic_pass(x) for x in reviews["factual"]))
    initial_clarity_pass = _critic_pass(reviews["clarity"])
    initial_style_pass = _critic_pass(reviews["style"])
    if (gate.get("decision") != "accept" or not initial_factual_pass
            or not initial_clarity_pass or not initial_style_pass):
        repair_attempted = True
        missing_tokens = []
        added_tokens = []
        for problem in gate.get("problems", []):
            for token, count in (problem.get("missing") or {}).items():
                missing_tokens.extend([str(token)] * int(count))
            for token, count in (problem.get("added") or {}).items():
                added_tokens.extend([str(token)] * int(count))
        repair_prompt = """Repair one academic paragraph without undoing its warranted style edits.
Use the complete paper as factual authority. Correct every preservation and critic failure below.
Every item listed as missing in the preservation problems must appear verbatim in the repaired paragraph. Every item listed as added must be removed or restored to the source form.
REQUIRED EXACT SURFACE TOKENS (including repeated counts): %s
ADDED TOKENS TO REMOVE OR RESTORE: %s
Keep every active finding in view. Return JSON only with keys paragraph and addressed_ids.

COMPLETE PAPER:
%s

ORIGINAL PARAGRAPH:
%s

CURRENT CANDIDATE:
%s

ACTIVE FINDINGS:
%s

PRESERVATION PROBLEMS:
%s

FACTUAL REVIEWS:
%s

CLARITY REVIEW:
%s

STYLE REVIEW:
%s
""" % (", ".join(missing_tokens) or "none", ", ".join(added_tokens) or "none",
       document, source, candidate,
       json.dumps(pl.present_findings(active), ensure_ascii=False, default=str),
       json.dumps(gate.get("problems", []), ensure_ascii=False, default=str),
       json.dumps(reviews["factual"], ensure_ascii=False, default=str),
       json.dumps(reviews["clarity"], ensure_ascii=False, default=str),
       json.dumps(reviews["style"], ensure_ascii=False, default=str))
        repair_provider = (review_providers or {}).get("repair", provider)
        repair_raw, repair_error = _call(
            repair_provider, call_ledger, repair_prompt, "repair", paragraph_id,
            round_index, variant_index,
            30000 + variant_index * 100000 + round_index)
        repair_value = None if repair_error else _parse(
            repair_raw, ("paragraph", "addressed_ids"))
        if repair_value and str(repair_value.get("paragraph", "")).strip():
            candidate = str(repair_value["paragraph"]).strip()
            parsed = repair_value
            gate = preservation_contract.check(source, candidate)
            reviews = _review_candidate(
                provider, call_ledger, document, source, state["current"],
                candidate, active, examples_block, paragraph_id, round_index,
                variant_index, review_providers=review_providers)
    try:
        if analyzer_lock is None:
            _analysis, fresh = an.analyze_paragraph(
                candidate, document, paper_id, pi, *analyzer_kit, section=section)
        else:
            with analyzer_lock:
                _analysis, fresh = an.analyze_paragraph(
                    candidate, document, paper_id, pi, *analyzer_kit, section=section)
    except Exception as exc:
        record.update(status="remeasure_failed", error="%s: %s" % (type(exc).__name__, exc))
        _restore_rejected_rows(rows, rows_before, active_ids, preserve_exposure=True)
        state["rounds"].append(record)
        state["status"] = "incomplete"
        state["round"] = round_index + 1
        _save(checkpoint, state)
        return state
    factual_pass = len(reviews["factual"]) == 2 and all(_critic_pass(x) for x in reviews["factual"])
    clarity_pass = _critic_pass(reviews["clarity"])
    style_pass = _critic_pass(reviews["style"])
    unresolved, regressions = _apply_round(rows, active, fresh, reviews)
    no_edit_disposition = all(rows[fid].get("status") == "inapplicable" for fid in active_ids)
    accepted = (gate.get("decision") == "accept" and _dash_free(candidate)
                and factual_pass and clarity_pass
                and style_pass and not unresolved and not regressions
                and (candidate.strip() != state["current"].strip() or no_edit_disposition))
    if accepted:
        state["current"] = candidate
    else:
        _restore_rejected_rows(rows, rows_before, active_ids, preserve_exposure=True)
    record.update(
        status="accepted" if accepted else "incomplete_review",
        candidate_text=candidate, candidate_sha256=_sha(candidate),
        addressed_ids=parsed.get("addressed_ids", []),
        repair_attempted=repair_attempted, repair_error=repair_error,
        preservation_decision=gate.get("decision"),
        preservation_problems=gate.get("problems", []),
        preservation_warnings=gate.get("warnings", []), dash_free=_dash_free(candidate),
        factual_pass=factual_pass,
        clarity_pass=clarity_pass, style_pass=style_pass,
        unresolved_active=unresolved, regressions=regressions,
        critics=reviews)
    state["rounds"].append(record)
    state["round"] = round_index + 1
    remaining = _pending(rows)
    if accepted and not remaining:
        state["status"] = "complete"
    elif accepted or getattr(provider, "name", None) != "fake":
        state["status"] = "running"
    else:
        state["status"] = "incomplete"
    _save(checkpoint, state)
    return state


def _comparison_votes(provider, call_ledger, source, candidate, example_rows,
                      paragraph_id, variant_index, review_providers=None):
    prompt = comparative_prompt(source, candidate, [r["text"] for r in example_rows])
    votes = {}
    details = []
    for judge in range(2):
        swapped = (judge + variant_index) % 2 == 1
        judged_prompt = (comparative_prompt(candidate, source, [r["text"] for r in example_rows])
                         if swapped else prompt)
        purpose = "comparative_review_%d" % (judge + 1)
        call_provider = (review_providers or {}).get(purpose, provider)
        raw, err = _call(call_provider, call_ledger, judged_prompt, purpose,
                         paragraph_id, 1000 + judge, variant_index,
                         50000 + variant_index * 100 + judge)
        value = None if err else _parse(raw, ("human_likeness", "readability", "unnecessary_edit"))
        if value is None:
            details.append({"status": "error", "error": err or "invalid comparison JSON"})
            continue
        mapped = {}
        for criterion in ("human_likeness", "readability"):
            answer = str(value.get(criterion, "tie")).upper()
            candidate_letter = "A" if swapped else "B"
            source_letter = "B" if swapped else "A"
            mapped[criterion] = "candidate" if answer == candidate_letter else (
                "incumbent" if answer == source_letter else "tie")
            votes["judge%d_%s" % (judge + 1, criterion)] = mapped[criterion]
        unnecessary = str(value.get("unnecessary_edit", "neither")).upper()
        candidate_letter = "A" if swapped else "B"
        if unnecessary == candidate_letter:
            votes["judge%d_unnecessary_edit" % (judge + 1)] = "incumbent"
        details.append({"status": "ok", "swapped": swapped, "mapped": mapped,
                        "reasons": value.get("reasons", [])})
    return votes, details


def rewrite_document(document, analysis, provider, out_dir, reference_corpus,
                     n_variants=N_VARIANTS, mode="full", analyzer_kit=None,
                     section=None, max_batch_chars=DEFAULT_BATCH_CHARS,
                     planning_provider=None, review_providers=None):
    """Run strict full mode and return text, paragraph reports and call summary.

    A call that ends with unresolved findings returns the source paragraph and records
    the exact incomplete state. Re-running with the same work directory resumes the
    saved variant rather than discarding work.
    """
    if mode != "full":
        raise ValueError("only full mode exists in this release")
    if n_variants != 3:
        raise ValueError("full mode requires exactly three independent variants")
    failures = analysis.get("execution_failures") or []
    planning_provider = planning_provider or provider
    review_providers = review_providers or {}
    if failures:
        raise FullModeIncomplete("analysis has execution failures: %s" % json.dumps(failures, ensure_ascii=False))
    if analyzer_kit is None:
        raise FullModeIncomplete("full mode requires the initialized analyzer, references and artifacts")
    os.makedirs(os.path.join(out_dir, "checkpoints"), exist_ok=True)
    call_ledger = CallLedger(os.path.join(out_dir, "call_ledger.jsonl"))
    paper_id = analysis["paper_id"]
    paragraphs = analysis["paragraphs"]
    example_rows, examples_block = _load_examples(reference_corpus, field=section)
    output, reports = [], []
    for pi, source in enumerate(paragraphs):
        final_path = os.path.join(out_dir, "checkpoints", "p%04d.final.json" % pi)
        if os.path.exists(final_path):
            with open(final_path, encoding="utf-8") as fh:
                saved = json.load(fh)
            if (saved.get("original_sha256") == _sha(source)
                    and saved.get("status") in ("complete", "complete_no_change", "safe_source_fallback")):
                saved["resumed"] = True
                output.append(saved["final_text"])
                reports.append(saved)
                continue
        paragraph_id = "%s:p%d" % (paper_id, pi)
        plan_path = os.path.join(out_dir, "checkpoints", "p%04d.plan.json" % pi)
        if os.path.exists(plan_path):
            with open(plan_path, encoding="utf-8") as fh:
                plan = json.load(fh)
            paragraph_plan.validate_plan(document, plan)
        else:
            plan, plan_error = _prepare_plan(document, source, planning_provider, call_ledger, paragraph_id)
            if plan is None:
                report = {"paragraph": pi, "original_sha256": _sha(source),
                          "final_sha256": _sha(source), "final_text": source,
                          "final_source": "source_incomplete", "status": "incomplete_plan",
                          "error": plan_error, "variants": [], "resumed": False}
                _save(final_path, report)
                output.append(source)
                reports.append(report)
                continue
            _save(plan_path, plan)
        plan_block = paragraph_plan.render_plan(document, plan)
        initial_rows = [dict(f) for f in analysis["findings"] if f.get("paragraph") == pi]
        applicability_path = os.path.join(
            out_dir, "checkpoints", "p%04d.applicability.json" % pi)
        initial_rows = _review_initial_inapplicable(
            document, source, initial_rows, provider, review_providers,
            call_ledger, paragraph_id, applicability_path, max_batch_chars)
        states = [None, None, None]
        analyzer_lock = threading.Lock()

        def run_one_variant(variant_index):
            checkpoint = os.path.join(out_dir, "checkpoints",
                                      "p%04d.v%d.json" % (pi, variant_index))
            while True:
                state = _run_variant(
                    document, paragraphs, pi, initial_rows, provider, call_ledger,
                    paper_id, analyzer_kit, variant_index, checkpoint, plan_block,
                    examples_block, max_batch_chars,
                    review_providers=review_providers, section=section,
                    analyzer_lock=analyzer_lock)
                if state.get("status") != "running":
                    return variant_index, state

        with ThreadPoolExecutor(max_workers=3, thread_name_prefix="deslop-variant") as pool:
            futures = [pool.submit(run_one_variant, variant_index)
                       for variant_index in range(3)]
            for future in as_completed(futures):
                variant_index, state = future.result()
                states[variant_index] = state
        generated = []
        variant_reports = []
        actionable = {r["id"] for r in initial_rows if r.get("status") in PENDING}
        source_distance = an.human_reference_distance(initial_rows)
        incumbent = Candidate(text=source, origin="source",
                              human_reference_distance=source_distance)
        for variant_index, state in enumerate(states):
            complete = state.get("status") == "complete" and not _pending(state["rows"])
            report = {"variant_index": variant_index, "status": state.get("status"),
                      "rounds": state.get("rounds", []),
                      "finding_status_counts": dict(_status_counts(state["rows"])),
                      "pending_ids": sorted(r["id"] for r in _pending(state["rows"])),
                      "actually_shown_ids": sorted(fid for fid, row in state["rows"].items()
                                                   if row.get("shown_calls")),
                      "current_sha256": _sha(state.get("current", source))}
            if complete and state.get("current", source).strip() != source.strip():
                candidate = state["current"]
                votes, compare = _comparison_votes(provider, call_ledger, source, candidate,
                                                    example_rows, paragraph_id, variant_index,
                                                    review_providers=review_providers)
                final_analysis, final_rows = an.analyze_paragraph(
                    candidate, document, paper_id, pi, *analyzer_kit, section=section)
                final_pending = [r for r in final_rows if r.get("status") in PENDING]
                resolved = {fid for fid, row in state["rows"].items()
                            if row.get("status") == "resolved"}
                regressions = {r["id"] for r in final_pending if r["id"] not in actionable}
                cand = Candidate(
                    text=candidate, origin="variant_%d" % variant_index,
                    contract_ok=(preservation_contract.check(source, candidate).get("decision") == "accept"
                                 and _dash_free(candidate)),
                    factual_decision="accurate", clarity_decision="pass",
                    style_decision="pass", grounded_additions_ok=True,
                    resolved_findings=resolved, regressed_findings=regressions,
                    human_reference_distance=an.human_reference_distance(final_rows),
                    comparative_votes=votes,
                    metadata={"comparison": compare})
                generated.append(cand)
                report["comparison"] = compare
                report["comparative_votes"] = votes
            variant_reports.append(report)
        chosen, selection = select_candidate(source, incumbent, generated, actionable)
        all_variants_complete = all(s.get("status") == "complete" and not _pending(s["rows"])
                                    for s in states)
        status = "complete" if chosen.origin != "source" else (
            "complete_no_change" if all_variants_complete else (
                "safe_source_fallback" if generated else "incomplete_variants"))
        report = {
            "paragraph": pi, "status": status, "original_sha256": _sha(source),
            "final_sha256": _sha(chosen.text), "final_text": chosen.text,
            "final_source": chosen.origin if chosen.origin != "source" else (
                "source_fallback" if (generated or all_variants_complete) else "source_incomplete"),
            "selection": selection, "n_findings": len(initial_rows),
            "finding_ids": [r["id"] for r in initial_rows],
            "variants": variant_reports, "ordering": ORDERING,
            "ordering_evidence": ORDERING_EVIDENCE, "resumed": False,
        }
        _save(final_path, report)
        output.append(chosen.text)
        reports.append(report)
    assembled = "\n\n".join(output)
    whole_gate = preservation_contract.check(document, assembled)
    whole_ok = whole_gate.get("decision") == "accept" and _dash_free(assembled)
    for report in reports:
        report["whole_document_gate"] = {
            "decision": whole_gate.get("decision"),
            "problems": whole_gate.get("problems", []),
            "warnings": whole_gate.get("warnings", []),
            "dash_free": _dash_free(assembled),
        }
    if not whole_ok:
        assembled = document
        for i, report in enumerate(reports):
            report["status"] = "incomplete_whole_document_gate"
            report["final_text"] = paragraphs[i]
            report["final_sha256"] = _sha(paragraphs[i])
            report["final_source"] = "source_incomplete"
    return assembled, reports, call_ledger.summary()


def _status_counts(rows):
    counts = defaultdict(int)
    for row in rows.values():
        counts[str(row.get("status"))] += 1
    return counts
