"""Package-owned promotion runner.

Every prior rewrite loop kept its promotion logic in a throwaway script, so the
correct helpers in ``paragraph_runtime`` were never the code that actually ran. The
four recurring runtime defects were:

  factual reviewers judged the previous draft, not the new candidate;
  a draft was promoted on a weak rule (changed + one finding resolved);
  closure dispositions from the critic were discarded for ordinary findings;
  critic findings were keyed by list position, so wording changes made an
       unresolved problem look resolved.

This module owns the single promotion decision the runner must call. It builds the
factual prompt itself from the exact candidate, proves by digest that the reviewers
saw that candidate, promotes only through ``paragraph_runtime.acceptance_decision``,
applies closure to every finding source, and refuses any critic finding without a
stable semantic key and a source anchor. No provider is imported here; the model
calls are injected, so the whole decision is exercisable without Bedrock.
"""
from . import paragraph_loop as loop
from . import paragraph_runtime as rt
from . import preservation_contract as pc
from . import candidate_selector as selector


def default_factual_prompt(whole_paper, original, previous_text, candidate_text):
    """Build the factual-review prompt from the exact candidate being promoted."""
    return loop.critic_prompts(whole_paper, original, previous_text, candidate_text, [])["factual"]


def _enforce_stable_identity(role, findings, reasons):
    """(4): every clarity/style finding needs a stable key and a source anchor."""
    keys = []
    for item in findings or []:
        try:
            keys.append(rt.critic_finding_key(role, item))
        except ValueError as exc:
            reasons.append("unstable critic identity (%s): %s" % (role, exc))
    return keys


def _run_critic(role, call, prompt, reasons):
    try:
        result = call(prompt if prompt is not None else "")
    except Exception as exc:  # a provider error is a failed review, never a silent pass
        reasons.append("%s critic call failed: %s: %s" % (role, type(exc).__name__, exc))
        return {"decision": "error", "findings": []}
    if not isinstance(result, dict):
        reasons.append("%s critic returned a non-object" % role)
        return {"decision": "error", "findings": []}
    _enforce_stable_identity(role, result.get("findings"), reasons)
    return {"decision": result.get("decision"), "findings": result.get("findings", [])}


def review_and_promote(*, whole_paper, original, previous_text, candidate_text,
                       active, previous_ledger, candidate_ledger,
                       factual_reviewers, clarity_critic, style_critic, closure_critic,
                       factual_prompt_builder=None,
                       clarity_prompt=None, style_prompt=None, closure_prompt=None,
                       min_factual_reviewers=2, operation="rewrite_paragraph",
                       contract_check=None, comparative_evidence=None):
    """Decide whether ``candidate_text`` may replace the current best paragraph.

    ``active`` are the ledger rows shown to the actor this round (list of dicts with
    an ``id``). ``previous_ledger`` and ``candidate_ledger`` are ``FindingLedger``
    objects measured on the previous best text and on the candidate. Returns a
    decision dict; ``promoted`` is true only when no gate reports a reason.
    """
    reasons = []

    # The exact preservation contract is a hard gate. Model reviewers supplement it;
    # they cannot waive a changed number, name, negation, condition, or protected span.
    check = contract_check or pc.check
    try:
        previous_preservation = check(original, previous_text, operation=operation)
        preservation = check(original, candidate_text, operation=operation)
    except Exception as exc:
        previous_preservation = {"decision": "reject", "problems": []}
        preservation = {"decision": "reject", "problems": [],
                        "error": "%s: %s" % (type(exc).__name__, exc)}
    new_contract_problems = selector.new_contract_problems(previous_preservation, preservation)
    if preservation.get("error") or new_contract_problems:
        cats = sorted({p.get("category", "unknown") for p in new_contract_problems})
        reasons.append("preservation contract regressed: %s" % (", ".join(cats) or preservation.get("error", "unknown")))

    # (1): build the factual prompt from the exact candidate and prove the reviewers
    # saw those bytes. A prompt built from a stale draft fails the digest gate.
    build = factual_prompt_builder or default_factual_prompt
    factual_prompt = build(whole_paper, original, previous_text, candidate_text)
    factual = rt.run_factual_reviewers(factual_prompt, factual_reviewers,
                                       expected_candidate=candidate_text)
    if (factual.get("reviewed_candidate_sha256") != rt.candidate_digest(candidate_text)
            or not factual.get("candidate_present")):
        reasons.append("stale factual digest: reviewers did not receive the promoted candidate")
    if len(factual.get("reviewers", [])) < min_factual_reviewers:
        reasons.append("fewer than %d factual reviewers ran" % min_factual_reviewers)

    # (4): clarity and style critics, each finding keyed by a stable semantic key.
    clarity = _run_critic("clarity", clarity_critic, clarity_prompt, reasons)
    style = _run_critic("style", style_critic, style_prompt, reasons)

    # (3): closure dispositions apply to every active finding from every source.
    try:
        closure = closure_critic(closure_prompt if closure_prompt is not None else "")
        closure_findings = closure.get("findings") if isinstance(closure, dict) else None
        missing = rt.apply_closure_dispositions(candidate_ledger, active, closure_findings or [])
    except ValueError as exc:
        missing = [row["id"] for row in active]
        reasons.append("closure findings malformed: %s" % exc)
    except Exception as exc:
        missing = [row["id"] for row in active]
        reasons.append("closure critic call failed: %s: %s" % (type(exc).__name__, exc))
    if missing:
        reasons.append("closure omitted active findings: %s" % ", ".join(missing))

    # Regression: a finding resolved on the previous best is no longer final.
    regressions = [fid for fid, row in previous_ledger.rows.items()
                   if row.get("status") == "resolved"
                   and candidate_ledger.rows.get(fid, {}).get("status") not in rt.FINAL]

    # (2): the only promotion path. Factual, clarity and style must pass; every active
    # finding must be disposed; no regression; no pending-backlog growth.
    critics = {"factual": {"decision": factual.get("decision")}, "clarity": clarity, "style": style}
    decision = rt.acceptance_decision(previous_text, candidate_text,
                                      previous_ledger, candidate_ledger,
                                      active, critics, regressions,
                                      comparative_evidence=comparative_evidence)
    reasons.extend(decision["reasons"])

    return {
        "promoted": not reasons,
        "reasons": reasons,
        "factual": factual,
        "preservation": preservation,
        "previous_preservation": previous_preservation,
        "new_contract_problems": new_contract_problems,
        "comparative_evidence": comparative_evidence or {},
        "critics": critics,
        "closure_missing": missing,
        "regressions": regressions,
        "acceptance": decision,
        "candidate_sha256": rt.candidate_digest(candidate_text),
        "reviewed_candidate_sha256": factual.get("reviewed_candidate_sha256"),
    }
