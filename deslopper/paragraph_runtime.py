"""Paragraph review and acceptance rules.

This module owns critic aggregation, closure application and draft promotion so a
runner cannot silently substitute a stale prompt or a weaker acceptance rule.
"""
import hashlib
import json
import re

PASS = {"pass", "accurate", "accept", "preserved", "meaning_preserved"}
FINAL = {"resolved", "inapplicable"}
DISPOSITIONS = FINAL | {"author_review"}


def normalize_decision(value):
    return str(value or "").strip().lower()


CANDIDATE_MARK = "CANDIDATE:\n"


def _normalize_text(text):
    return " ".join(str(text or "").split())


def candidate_digest(text):
    """Digest of a paragraph after whitespace normalization.

    Two drafts with the same words and the same order have the same digest, so the
    gate reacts to a genuinely different candidate, not to reflowed whitespace.
    """
    return hashlib.sha256(_normalize_text(text).encode("utf-8")).hexdigest()


def embedded_candidate(prompt):
    """Return the candidate region embedded in a critic prompt, or None.

    Package critic prompts place the candidate last, after ``CANDIDATE:\\n``. The
    the promotion runner reads this region back to prove the reviewers saw the exact
    bytes of the candidate being promoted, which is the thread-96 defect where the
    factual prompt was built from the previous draft.
    """
    if not isinstance(prompt, str):
        return None
    idx = prompt.rfind(CANDIDATE_MARK)
    if idx < 0:
        return None
    return prompt[idx + len(CANDIDATE_MARK):]


def run_factual_reviewers(candidate_prompt, reviewer_calls, expected_candidate=None):
    """Send the exact candidate prompt to every factual reviewer.

    The returned ``reviewed_candidate_sha256`` is the digest of the candidate region
    actually present in the prompt that was sent, so a caller can prove the reviewers
    judged the promoted candidate rather than a stale draft. ``candidate_present`` is
    true only when ``expected_candidate`` is embedded verbatim in that region.
    """
    rows = []
    for name, call in reviewer_calls:
        result = call(candidate_prompt)
        if not isinstance(result, dict):
            result = {"decision": "error", "errors": ["reviewer returned non-object"]}
        rows.append({"model": name, "result": result})
    passed = bool(rows) and all(normalize_decision(r["result"].get("decision")) in PASS for r in rows)
    region = embedded_candidate(candidate_prompt)
    reviewed_candidate_sha256 = candidate_digest(region) if region is not None else None
    candidate_present = bool(
        expected_candidate is not None and region is not None
        and _normalize_text(expected_candidate) in _normalize_text(region))
    return {
        "decision": "accurate" if passed else "inaccurate",
        "reviewers": rows,
        "reviewed_prompt_sha256": hashlib.sha256(candidate_prompt.encode("utf-8")).hexdigest(),
        "reviewed_candidate_sha256": reviewed_candidate_sha256,
        "candidate_present": candidate_present,
        "errors": [e for r in rows for e in r["result"].get("errors", r["result"].get("factual_errors", []))],
        "grounded_additions": [g for r in rows for g in r["result"].get("grounded_additions", [])],
    }


def closure_map(findings):
    out = {}
    for item in findings or []:
        if not isinstance(item, dict):
            raise ValueError("closure finding must be an object")
        fid = item.get("id")
        if not isinstance(fid, str) or not fid:
            raise ValueError("closure finding requires the exact ledger id")
        if fid in out:
            raise ValueError("duplicate closure finding id: %s" % fid)
        out[fid] = item
    return out


def apply_closure_dispositions(ledger, active, closure_findings):
    """Apply critic dispositions to every source family, never critic-only rows."""
    by_id = closure_map(closure_findings)
    missing = []
    for row in active:
        fid = row["id"]
        decision = by_id.get(fid)
        if decision is None:
            missing.append(fid)
            continue
        status = decision.get("status")
        if status in DISPOSITIONS:
            ledger.dispose(fid, status, decision.get("reason", "closure critic disposition"))
        elif status not in {"unresolved", "regressed"}:
            raise ValueError("invalid closure status for %s: %r" % (fid, status))
    return missing


def critic_finding_key(role, item):
    """Require a semantic key or stable anchor instead of a list position."""
    if not isinstance(item, dict):
        raise ValueError("critic finding must be an object")
    key = item.get("key") or item.get("finding_key") or item.get("id")
    anchor = item.get("anchor") or item.get("span")
    if not key or not anchor:
        raise ValueError("critic finding requires key and anchor")
    clean = re.sub(r"\s+", " ", str(key).strip().lower())
    anchored = re.sub(r"\s+", " ", str(anchor).strip().lower())
    return "%s:%s:%s" % (role, clean, hashlib.sha256(anchored.encode("utf-8")).hexdigest()[:16])


def pending_count(ledger):
    return sum(1 for row in ledger.rows.values() if row.get("status") in {"unresolved", "regressed"})


def acceptance_decision(previous_text, candidate_text, previous_ledger, candidate_ledger,
                        active, critics, regressions, comparative_evidence=None):
    reasons = []
    changed = " ".join(previous_text.split()) != " ".join(candidate_text.split())
    if not changed:
        reasons.append("candidate is unchanged")
    if changed and not active:
        reasons.append("no actionable findings justify replacing the incumbent")
    for role in ("factual", "clarity", "style"):
        if normalize_decision(critics.get(role, {}).get("decision")) not in PASS:
            reasons.append("%s critic did not pass" % role)
    unresolved_active = [row["id"] for row in active
                         if candidate_ledger.rows.get(row["id"], {}).get("status") not in FINAL]
    if unresolved_active:
        reasons.append("active findings remain: %s" % ", ".join(unresolved_active))
    if regressions:
        reasons.append("resolved findings regressed: %s" % ", ".join(sorted(regressions)))
    before = pending_count(previous_ledger)
    after = pending_count(candidate_ledger)
    if after > before:
        reasons.append("pending backlog grew from %d to %d" % (before, after))
    comparative_positive = bool((comparative_evidence or {}).get("positive"))
    if changed and not comparative_positive:
        reasons.append("no positive comparative human-reference evidence")
    if changed and after >= before:
        reasons.append("candidate did not improve the incumbent: pending backlog stayed at %d" % after)
    return {"accepted": not reasons, "reasons": reasons, "pending_before": before, "pending_after": after}
