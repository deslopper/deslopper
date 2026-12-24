#!/usr/bin/env python3
"""Detect prose that undercuts the paper's own contribution.

The complaint this answers: model-written paper text volunteers caveats, stacks hedges and
talks down the work, and a draft that carries it into the abstract or the results gives a
reviewer the rejection argument for free.

The design decision that matters: this is a PLACEMENT rule, not a removal rule. Published
papers do carry caveats, and NeurIPS and ICLR require a limitations statement, so a detector
that simply deleted qualification would trade one rejection route for another. What the
measurement shows is that published papers put caveats in the discussion and keep them out of
the abstract and the results.

Measured on 225 published third-party papers, 3,186 paragraphs, 347,019 words, by section:

  section          caveat markers per 100k   stacked hedging, share of sentences
  abstract                    0.0                      0.00%
  introduction                2.0                      0.47%
  related work                6.7                      0.40%
  method                      6.7                      0.61%
  results                     1.5                      0.23%
  discussion                 10.4                      0.32%
  limitations                 0.0                      1.75%
  all sections                4.6                      0.43%

Zero caveat markers in 189 published abstracts covering 26,461 words. Zero stacked hedges.
That is the cleanest number in the whole study and it is what the abstract rule rests on.

Rates by who wrote it, per 100,000 words:

  family                    small        public       published   model prose about
                            reference    reference    papers      the small reference
  volunteered caveat          0.0         18.0          7.5          22.7
  contribution undercut       6.6          0.0         14.4          17.9
  stacked hedging (share)    0.27%        1.43%         0.53%        1.14%

The small set of published reference papers contain ZERO volunteered caveat markers across 204
paragraphs. Model prose about those same papers runs 3 times the published rate.

THREE FAMILIES WERE TESTED AND REFUTED. No detector is built for them, because the data says
models produce them LESS than published papers do, and flagging them would push the author to
delete ordinary published practice:

  self-deprecating method words (naive, crude, ad hoc, simplistic):
      model prose 16.5 per 100k against published papers 23.3 and the small set of published reference papers 19.8.
      Models use FEWER. Not a machine habit.
  apologetic register (unfortunately, regrettably, we failed, we lack, we could not):
      model prose 2.7 against published papers 6.3. Models use FEWER. The public reference papers are the highest
      of any corpus at 27.0.
      `we were unable to` was measured under the volunteered-caveat family instead. It is
      retained only as a placement cue: report it in an abstract or results, and accept it
      in discussion or limitations.
  dramatized failure (catastrophic, fundamentally flawed, completely fails):
      model prose 4.6 against published papers 4.3. Indistinguishable.

One false-positive source is known and left in deliberately, with its severity lowered:
`preliminary` matches the contribution-undercut family and is often legitimate
("preliminary experiments confirmed"). The undercut family is also the weakest of the three,
1.24 times the published rate, and published results sections carry the highest undercut rate
of any body section at 18.2 per 100k, so a flag there is more likely scope language than
self-sabotage.
"""

import re

# Section buckets, matched against a heading. The bucket decides the threshold, so a caveat
# in the discussion is expected practice and the same sentence in the abstract is not.
SECTION_PATTERNS = [
    ("abstract", r"abstract"),
    ("introduction", r"introduc"),
    ("related_work", r"related|background|prior work"),
    ("method", r"method|model|approach|algorithm|setup|design|theor|prelim|formul"),
    ("results", r"experim|result|evaluat|analys|abl|finding"),
    ("limitations", r"limitation|threat|caveat|scope"),
    ("discussion", r"discuss|conclu|future|summary|outlook|broader impact"),
]

# Published rate per 100,000 words, and the acceptable share of sentences carrying two or
# more hedges. A section not listed falls back to the all-sections figure.
PUBLISHED_CAVEAT_PER_100K = {
    "abstract": 0.0, "introduction": 2.0, "related_work": 6.7, "method": 6.7,
    "results": 1.5, "discussion": 10.4, "limitations": 0.0, "unknown": 4.6,
}
PUBLISHED_STACKED_HEDGE_SHARE = {
    "abstract": 0.0000, "introduction": 0.0047, "related_work": 0.0040, "method": 0.0061,
    "results": 0.0023, "discussion": 0.0032, "limitations": 0.0175, "unknown": 0.0043,
}
# Sections where volunteering a caveat is the paper's job rather than a defect.
CAVEAT_HOME = {"discussion", "limitations"}

CAVEAT_MARKERS = [
    (r"\bit is worth noting\b", "it is worth noting"),
    (r"\bwe acknowledge\b", "we acknowledge"),
    (r"\badmittedly\b", "admittedly"),
    (r"\bto be fair\b", "to be fair"),
    (r"\bimportant (?:limitation|caveat)\b", "important limitation"),
    (r"\bsignificant (?:limitation|caveat)\b", "significant limitation"),
    (r"\bone caveat\b", "one caveat"),
    (r"\bthat said\b", "that said"),
    (r"\bwe cannot (?:rule out|exclude)\b", "we cannot rule out"),
    (r"\bit is possible that\b", "it is possible that"),
    (r"\bmay be due to\b", "may be due to"),
    (r"\bcould be explained by\b", "could be explained by"),
    (r"\bwe were unable to\b", "we were unable to"),
]

UNDERCUT_MARKERS = [
    (r"\bwe (?:make no|do not|don't) claim\b", "we make no claim"),
    (r"\bmerely\b", "merely"),
    (r"\bnothing more than\b", "nothing more than"),
    (r"\bonly a (?:first|preliminary|partial)\b", "only a first step"),
    (r"\ba first step\b", "a first step"),
    (r"\bproof of concept\b", "proof of concept"),
    (r"\bshould not be (?:taken|read|interpreted) as\b", "should not be taken as"),
    (r"\bdoes not constitute\b", "does not constitute"),
    (r"\bfalls short of\b", "falls short of"),
    (r"\bwe stop short of\b", "we stop short of"),
    (r"\bpreliminary\b", "preliminary"),
]

HEDGE_WORDS = [
    r"\bmay\b", r"\bmight\b", r"\bcould\b", r"\bpossibly\b", r"\bperhaps\b",
    r"\bpotentially\b", r"\bsuggests?\b", r"\bappears? to\b", r"\bseems? to\b",
    r"\btends? to\b", r"\bsomewhat\b", r"\brelatively\b", r"\bpresumably\b",
    r"\barguably\b", r"\bto some extent\b", r"\bin principle\b", r"\bin some cases\b",
]
HEDGE_RE = re.compile("|".join(HEDGE_WORDS), re.I)

# A rival explanation offered without being answered is the single most usable line a
# reviewer can quote back. Detected separately because the fix differs: answer it or move it.
UNANSWERED_RIVAL = re.compile(
    r"\b(?:it is possible that|may be due to|could be explained by|we cannot (?:rule out|exclude)|"
    r"an alternative explanation|might instead)\b", re.I)
ANSWER_MARKERS = re.compile(
    r"\b(?:we rule (?:this|it) out|we control for|the control|we test(?:ed)? this|"
    r"to check this|this is excluded by|we address this|inconsistent with)\b", re.I)


SECONDARY_CRITERION_DEFEAT = [
    r"\bthe main result weakened\b",
    r"\bthe positive result did not replicate\b",
    r"\ba real loss of significance\b",
    r"\bonly\s+(?:\w+|\d+)\s+seeds? (?:were|was) positive\b",
    r"\bsuperiority was not established\b",
    r"\bfailed to establish superiority\b",
    r"\bdid not achieve (?:statistical )?significance\b",
]
SECONDARY_CRITERION_RE = re.compile("|".join(SECONDARY_CRITERION_DEFEAT), re.I)


def section_bucket(heading):
    if not heading:
        return "unknown"
    low = heading.lower()
    for name, pattern in SECTION_PATTERNS:
        if re.search(pattern, low):
            return name
    return "unknown"


def _hits(text, markers):
    out = []
    for pattern, label in markers:
        for m in re.finditer(pattern, text, re.I):
            out.append((label, m.group(0)))
    return out


def diagnose_self_sabotage(sentence_text, section="unknown", next_sentence_text=""):
    """Return a list of dicts in the same shape sentence_diagnose uses.

    `section` is a bucket from section_bucket(). It decides severity, because the same
    sentence is correct practice in a discussion and a liability in an abstract.
    """
    found = []
    in_home = section in CAVEAT_HOME
    pub_rate = PUBLISHED_CAVEAT_PER_100K.get(section, PUBLISHED_CAVEAT_PER_100K["unknown"])

    for label, matched in _hits(sentence_text, CAVEAT_MARKERS):
        if section == "abstract":
            sev, why = 4, ("Published abstracts do not do this at all: zero caveat markers "
                           "across 189 abstracts and 26,461 words of published papers. A "
                           "reviewer reading the abstract meets the weakness before the "
                           "contribution.")
        elif section == "results":
            sev, why = 3, ("Published results sections carry 1.5 caveat markers per 100,000 "
                           "words, the lowest of any body section. Model prose about the "
                           "small set of published reference papers runs 22.7. State the result here and put the qualification where it "
                           "belongs.")
        elif in_home:
            sev, why = 0, (f"This is where a caveat belongs: published papers run "
                           f"{pub_rate} per 100,000 words in this section. Keep it, and say "
                           f"it once rather than repeatedly.")
        else:
            sev, why = 2, (f"Published papers run {pub_rate} caveat markers per 100,000 "
                           f"words in this section against 22.7 in model prose about this "
                           f"small set of published reference papers. Its 8 papers contain zero across "
                           f"204 paragraphs.")
        found.append({
            "root_cause": ("volunteered caveat in the wrong place" if sev else
                           "volunteered caveat, correctly placed"),
            "span": matched,
            "why": why,
            "rewrite_strategy": (
                "Move the qualification to the discussion or limitations section and state "
                "it once. If it belongs here, make it a bounded scope statement attached to "
                "the claim, such as 'under the conditions measured', rather than an aside "
                "that invites the reader to doubt the result."
                if sev else "Leave it. Check that it is not repeated elsewhere."),
            "measured_support": (f"caveat markers per 100,000 words: small set of published reference papers 0.0, "
                                 f"published papers {pub_rate} in this section and 4.6 "
                                 f"overall, model prose about the small set of published reference papers 22.7"),
            "severity": sev,
        })

    hedges = HEDGE_RE.findall(sentence_text)
    if len(hedges) >= 2:
        share = PUBLISHED_STACKED_HEDGE_SHARE.get(
            section, PUBLISHED_STACKED_HEDGE_SHARE["unknown"])
        if section == "abstract":
            sev = 4
        elif section == "limitations":
            sev = 0
        elif section == "results":
            sev = 3
        else:
            sev = 2
        found.append({
            "root_cause": ("stacked hedging" if sev else "stacked hedging, acceptable here"),
            "span": ", ".join(sorted({h.strip().lower() for h in hedges}))[:80],
            "why": (f"{len(hedges)} hedge words in one sentence. Published papers put two or "
                    f"more hedges in {share:.2%} of sentences in this section, against "
                    f"1.14 percent in model prose about the small set of published reference papers and 0.27 "
                    f"percent in the small set of published reference papers. Each hedge subtracts from the "
                    f"claim, and stacking them leaves the reader unsure anything was shown."),
            "rewrite_strategy": (
                "Keep one qualification, the one the evidence requires, and delete the rest. "
                "Prefer a bounded statement of scope over a chain of modal verbs: 'holds for "
                "the three datasets tested' rather than 'may possibly suggest'."
                if sev else "Acceptable in this section. Check it is not the third such "
                            "sentence in a row."),
            "measured_support": (f"share of sentences with two or more hedges: small set of published reference papers "
                                 f"papers 0.27 percent, published papers {share:.2%} in this "
                                 f"section, model prose about the small set of published reference papers 1.14 "
                                 f"percent"),
            "severity": sev,
        })

    for label, matched in _hits(sentence_text, UNDERCUT_MARKERS):
        if in_home:
            continue
        weak = (label == "preliminary")
        sev = 1 if (weak or section == "results") else 2
        found.append({
            "root_cause": "wording that talks the contribution down",
            "span": matched,
            "why": (("'preliminary' is often legitimate, as in 'preliminary experiments', so "
                     "check this one by eye. " if weak else "")
                    + "Model prose about the small set of published reference papers carries this family at 17.9 "
                    "per 100,000 words against 14.4 in published papers, the weakest of the "
                    "three effects at 1.24 times. In the abstract or a contribution "
                    "statement it reads as the author pre-conceding the point."
                    + (" Published results sections carry the highest undercut rate of any "
                       "body section, 18.2 per 100,000 words, so a flag here is more likely "
                       "scope language than self-sabotage."
                       if section == "results" else "")),
            "rewrite_strategy": ("State what the work does establish, then bound it. "
                                 "'We establish X for Y' rather than 'this is only a first "
                                 "step toward X'."),
            "measured_support": ("contribution-undercut markers per 100,000 words: small set of published reference papers "
                                 "papers 6.6, published papers 14.4, model prose about the "
                                 "small set of published reference papers 17.9"),
            "severity": sev,
        })

    if UNANSWERED_RIVAL.search(sentence_text) and not ANSWER_MARKERS.search(
            sentence_text + " " + (next_sentence_text or "")):
        found.append({
            "root_cause": "rival explanation offered and not answered",
            "span": (UNANSWERED_RIVAL.search(sentence_text).group(0)),
            "why": ("The sentence raises an alternative explanation for the result and "
                    "neither it nor the next sentence answers it. This is the most directly "
                    "quotable line a reviewer can take: the paper has supplied the objection "
                    "and left it standing."),
            "rewrite_strategy": ("Either answer it in the same place, naming the control or "
                                 "the evidence that excludes it, or remove it and let the "
                                 "limitations section carry it. Do not raise it and walk "
                                 "away."),
            "measured_support": None,
            "severity": 3,
        })

    secondary = SECONDARY_CRITERION_RE.search(sentence_text)
    if secondary:
        found.append({
            "root_cause": "secondary strict-superiority criterion framed as the main failure",
            "span": secondary.group(0),
            "why": ("The sentence follows the result with defeat language about a narrower "
                    "strict-superiority question. That ordering makes the secondary test "
                    "sound like the experiment's objective and invites a reviewer to ignore "
                    "the result the experiment was designed to establish."),
            "rewrite_strategy": ("Lead with the actual experimental result and what it "
                                 "establishes. If strict superiority is relevant, state it "
                                 "afterwards as a separate, bounded comparison. Keep every "
                                 "number and do not hide a null result; correct the hierarchy "
                                 "of claims rather than the evidence."),
            "measured_support": None,
            "severity": 3,
            "provenance": "maintainer-derived editorial cue",
            "rule_id": "E7",
        })

    return found


REFUTED_FAMILIES = {
    "self_deprecating_method": (
        "models 16.5 per 100k, published papers 23.3, small set of published reference papers 19.8: models use FEWER"),
    "apologetic_register": (
        "models 2.7 per 100k, published papers 6.3, public reference papers 27.0: models use FEWER"),
    "dramatized_failure": (
        "models 4.6 per 100k, published papers 4.3: indistinguishable"),
}
