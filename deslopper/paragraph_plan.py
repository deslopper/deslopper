"""Whole-paper-grounded paragraph plan.

Earlier stages targeted individual slop findings but never gave the actor a plan for
the paragraph as a whole: which propositions it should state, in what order, how each
is grounded in the paper, and how the propositions relate. Without that, the rewrite
swaps vocabulary but keeps the model's proposition order and contribution scaffolding,
which is exactly what a maintainer rejected.

A paragraph plan is a list of propositions plus a target order. Each proposition
carries:

  id                 a stable short id used by the target order;
  text               the proposition stated plainly, for the actor to realize;
  role               its rhetorical role in the paragraph (background, claim, ...);
  relation_to_prev   its discourse relation to the proposition before it in the
                     target order (elaboration, contrast, cause, ...);
  support_spans      one or more EXACT spans from the complete paper that ground it.

This module does not call a model. It validates a plan deterministically: every
proposition must be grounded by at least one exact span of the complete paper
(whitespace-normalized), so an ungrounded (invented) proposition is rejected rather
than silently reaching the actor; the target order must be a permutation of the
proposition ids, so no proposition is dropped and none is invented. ``render_plan``
produces the block that ``paragraph_loop.actor_prompt`` already accepts as
``plan_block``.
"""

RHETORICAL_ROLES = {
    "background", "problem", "gap", "motivation", "definition", "claim",
    "approach", "method", "assumption", "evidence", "result", "comparison",
    "limitation", "implication", "transition",
}

DISCOURSE_RELATIONS = {
    "none", "elaboration", "contrast", "concession", "cause", "result",
    "condition", "background", "sequence", "restatement", "evidence", "exemplification",
}


class PlanError(ValueError):
    """Raised when a plan is ungrounded, drops a proposition, or invents one."""


def _normalize(text):
    return " ".join((text or "").split())


def span_is_grounded(whole_paper, span):
    """True when ``span`` appears verbatim (whitespace-normalized) in the paper."""
    span_n = _normalize(span)
    return bool(span_n) and span_n in _normalize(whole_paper)


def validate_plan(whole_paper, plan):
    """Validate a plan against the complete paper. Returns the plan or raises PlanError."""
    props = plan.get("propositions")
    if not isinstance(props, list) or not props:
        raise PlanError("plan has no propositions")

    ids = []
    paper_n = _normalize(whole_paper)
    for i, p in enumerate(props):
        pid = p.get("id")
        if not isinstance(pid, str) or not pid.strip():
            raise PlanError("proposition %d has no id" % i)
        if pid in ids:
            raise PlanError("duplicate proposition id: %s" % pid)
        ids.append(pid)
        if not _normalize(p.get("text")):
            raise PlanError("proposition %s has no text" % pid)
        role = p.get("role")
        if role not in RHETORICAL_ROLES:
            raise PlanError("proposition %s has unknown rhetorical role: %r" % (pid, role))
        rel = p.get("relation_to_prev", "none")
        if rel not in DISCOURSE_RELATIONS:
            raise PlanError("proposition %s has unknown discourse relation: %r" % (pid, rel))
        spans = p.get("support_spans") or []
        if not isinstance(spans, list) or not spans:
            raise PlanError("proposition %s is ungrounded: no support_spans" % pid)
        for span in spans:
            if _normalize(span) not in paper_n:
                raise PlanError("proposition %s support span is not found verbatim in the paper: %r"
                                % (pid, span))

    order = plan.get("target_order")
    if not isinstance(order, list) or not order:
        raise PlanError("plan has no target_order")
    if sorted(order) != sorted(ids):
        missing = [x for x in ids if x not in order]
        invented = [x for x in order if x not in ids]
        raise PlanError("target_order must be a permutation of proposition ids; "
                        "missing=%s invented=%s" % (missing, invented))
    return plan


def render_plan(whole_paper, plan, validate=True):
    """Render a validated plan as the actor's PARAGRAPH PLAN block, in target order."""
    if validate:
        validate_plan(whole_paper, plan)
    by_id = {p["id"]: p for p in plan["propositions"]}
    lines = []
    framing = _normalize(plan.get("framing_notes"))
    if framing:
        lines.append("FRAMING: %s" % framing)
        lines.append("")
    for n, pid in enumerate(plan["target_order"], 1):
        p = by_id[pid]
        lines.append("%d. [%s] (%s) %s" % (n, p["role"], p.get("relation_to_prev", "none"),
                                           _normalize(p["text"])))
        for span in p["support_spans"]:
            lines.append("     support: \"%s\"" % _normalize(span))
    return "\n".join(lines)
