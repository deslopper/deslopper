"""Evidence-based candidate selection for the full Deslopper.

The selector never assumes that rewriting is better than keeping the current best
paragraph. The source and incumbent are first-class candidates. A generated draft
may replace the incumbent only when it fixes an actionable finding, preserves the
scientific contract, introduces no regression, and has positive comparative evidence
from human academic references or blinded comparative review.

No detector result or detector span is accepted by this module.
"""
from dataclasses import dataclass, field
import difflib
import re


PASS = {"pass", "accurate", "accept", "preserved", "meaning_preserved"}


def _decision(value):
    return str(value or "").strip().lower()


def word_change_fraction(a, b):
    left = re.findall(r"\w+", str(a).lower())
    right = re.findall(r"\w+", str(b).lower())
    match = difflib.SequenceMatcher(None, left, right, autojunk=False)
    kept = sum(block.size for block in match.get_matching_blocks())
    return 1.0 - kept / max(1, len(left))


def new_contract_problems(previous_result, candidate_result):
    """Return only preservation problems introduced or made worse after the incumbent."""
    previous = (previous_result or {}).get("problems", [])
    def covered(problem):
        peers = [p for p in previous if p.get("category") == problem.get("category")
                 and p.get("kind") == problem.get("kind")]
        for peer in peers:
            ok = True
            for field in ("missing", "added"):
                now = problem.get(field) or {}
                before = peer.get(field) or {}
                if isinstance(now, dict):
                    if any(int(count) > int(before.get(key, 0)) for key, count in now.items()):
                        ok = False
                elif now != before:
                    ok = False
            for field in ("term", "original", "new"):
                if problem.get(field) is not None and problem.get(field) != peer.get(field):
                    ok = False
            if ok:
                return True
        return False
    return [problem for problem in (candidate_result or {}).get("problems", []) if not covered(problem)]


@dataclass
class Candidate:
    text: str
    origin: str
    contract_ok: bool = True
    factual_decision: str = "accurate"
    clarity_decision: str = "pass"
    style_decision: str = "pass"
    grounded_additions_ok: bool = True
    resolved_findings: set = field(default_factory=set)
    regressed_findings: set = field(default_factory=set)
    human_reference_distance: float = None
    comparative_votes: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def critics_pass(self):
        return all(_decision(x) in PASS for x in (
            self.factual_decision, self.clarity_decision, self.style_decision))


def _comparative_evidence(candidate, incumbent):
    """Return positive evidence count, losses, and distance gain.

    Votes are blinded judgments keyed by criterion, for example human_likeness and
    readability. Values are "candidate", "incumbent", or "tie". One loss blocks a
    generated candidate. A strictly smaller human-reference distance is independent
    positive evidence. Missing evidence never counts as improvement.
    """
    wins = sum(v == "candidate" for v in candidate.comparative_votes.values())
    losses = sum(v == "incumbent" for v in candidate.comparative_votes.values())
    gain = None
    if candidate.human_reference_distance is not None and incumbent.human_reference_distance is not None:
        gain = incumbent.human_reference_distance - candidate.human_reference_distance
    return wins, losses, gain


def select_candidate(source, incumbent, generated, actionable_findings):
    """Choose a paragraph without allowing gratuitous or weakly supported edits.

    ``incumbent`` is the best verified version so far and may itself be the source or
    a historically successful version. If there are no actionable findings, it is
    returned unchanged. Generated candidates must resolve at least one actionable
    finding, have no factual/style/clarity/grounding failure, introduce no regression,
    and beat the incumbent through a blinded comparative vote or a strictly smaller
    distance to matched human references. Ties preserve the incumbent.
    """
    actionable = set(actionable_findings or ())
    if not actionable:
        return incumbent, {"decision": "keep_incumbent", "reason": "no actionable findings"}

    eligible = []
    rejected = []
    for candidate in generated:
        reasons = []
        if candidate.text.strip() == incumbent.text.strip():
            reasons.append("unchanged")
        if not candidate.contract_ok:
            reasons.append("scientific contract failed")
        if not candidate.critics_pass():
            reasons.append("factual, clarity, or style critic failed")
        if not candidate.grounded_additions_ok:
            reasons.append("an added proposition lacks whole-paper support")
        if candidate.regressed_findings:
            reasons.append("resolved findings regressed")
        fixed = actionable & set(candidate.resolved_findings)
        if not fixed:
            reasons.append("no actionable finding was resolved")
        wins, losses, gain = _comparative_evidence(candidate, incumbent)
        if losses:
            reasons.append("blinded comparative review preferred the incumbent")
        if wins == 0 and not (gain is not None and gain > 0):
            reasons.append("no positive human-reference evidence")
        if gain is not None and gain < 0:
            reasons.append("moved away from matched human references")
        if reasons:
            rejected.append({"origin": candidate.origin, "reasons": reasons})
            continue
        eligible.append((candidate, wins, gain or 0.0, len(fixed),
                         -word_change_fraction(incumbent.text, candidate.text)))

    if not eligible:
        return incumbent, {"decision": "keep_incumbent", "reason": "no candidate proved improvement",
                           "rejected": rejected}
    # Evidence first, then number of real fixes, then smallest unnecessary change.
    eligible.sort(key=lambda row: (row[1], row[2], row[3], row[4]), reverse=True)
    chosen = eligible[0][0]
    return chosen, {"decision": "replace_incumbent", "origin": chosen.origin,
                    "rejected": rejected}


def actor_prompt(original, incumbent, whole_paper, actionable_findings, human_examples):
    """Build a detector-free actor prompt for structural academic editing."""
    findings = "\n".join("- " + str(x) for x in actionable_findings) or "- none"
    examples = "\n\n".join(str(x) for x in human_examples) or "none"
    return f"""Rewrite only if the incumbent has a demonstrated problem.

The objective is natural human academic prose, not maximal explicitness. Preserve useful irregularity and the author's level of compression. Do not add a definition, transition, summary, or explanation merely because it would be correct. If an edit is warranted, change paragraph construction where useful: grammatical subject, given-to-new order, placement of evidence relative to the claim, or sentence grouping. Do not perform synonym-only polishing.

Preserve every claim, number, citation, technical term, qualifier, negation, attribution, condition, and causal direction. Added propositions require explicit support in the whole paper. You may return the incumbent unchanged.

ACTIONABLE FINDINGS:
{findings}

HUMAN ACADEMIC REFERENCES FOR STYLE ONLY:
{examples}

ORIGINAL CONTENT AUTHORITY:
{original}

CURRENT VERIFIED INCUMBENT:
{incumbent}

WHOLE PAPER CONTEXT:
{whole_paper}

Return JSON only:
{{"text":"the complete paragraph", "resolved_findings":["exact finding ids"], "added_propositions":[{{"text":"...", "support":"exact paper span"}}], "structural_changes":["..."]}}"""


def comparative_prompt(incumbent, candidate, human_examples):
    """Build a blinded pairwise review prompt; callers should randomize A/B order."""
    examples = "\n\n".join(str(x) for x in human_examples) or "none"
    return f"""Compare two versions of one research paragraph against the human academic references. Judge naturalness and readability separately from factual correctness. Penalize unnecessary explanation, stock signposting, uniform sentence construction, and edits that merely replace words. Prefer leaving good prose alone. Do not guess which version was generated.

HUMAN REFERENCES:
{examples}

VERSION A:
{incumbent}

VERSION B:
{candidate}

Return JSON only:
{{"human_likeness":"A|B|tie", "readability":"A|B|tie", "unnecessary_edit":"A|B|neither", "reasons":["concrete textual reason"]}}"""
