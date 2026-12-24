#!/usr/bin/env python3
"""Machine-distinctive vocabulary, scored from corpora rather than hand written.

Method: log-odds ratio with an informative Dirichlet prior (Monroe, Colaresi and Quinn
2008), which is the standard way to compare word usage between two corpora and, unlike
tf-idf or a raw frequency ratio, is not dominated by rare words. A term must appear in at
least 5 distinct machine documents to be listed.

The tiers below exist because the evidence differs sharply between them, and collapsing
them into one ban list is what makes such lists untrustworthy.

Sources: a subject-controlled paired comparison (794 model texts written about 159 reference
paragraphs by nine model versions) and a genre-matched comparison of model-written paper prose
with 225 published third-party papers. Tier 3 is not used.

`consequential` leans to model text, but human authors use it in the same frame: published
papers contain "a simple but consequential premise" and "a previously unreported but
consequential hyperparameter". With genre matched it reaches 44.5 against 15.3 per
million, about three times. So it
is a real machine lean, not a machine-exclusive word. Flag it, do not ban it.
"""

# ---------------------------------------------------------------------------
# Tier 1. Subject controlled and artifact audited. The strongest evidence here.
# From the paired run: 794 model texts written about reference paragraphs, so both
# sides discuss identical content. 48 of the top 60 terms survived two artifact checks;
# these are those that also survived the check where the model never saw the reference text,
# so they cannot be echoes of it.
# ---------------------------------------------------------------------------
TIER1_SUBJECT_CONTROLLED = [
    "actually", "essentially", "key", "practical", "meaningful", "specific",
    "directly", "likely", "sensitive", "experimental", "core", "distinction",
    "gap", "contrast", "matter", "decision", "signal", "structure", "weight",
    "observation", "demonstration", "exhibit", "quality", "limitation",
    "leverage", "guarantee", "treat", "address", "surface", "scale", "target",
    "cost", "reference", "likelihood", "space", "class", "member", "share",
    "single", "build",
]

# ---------------------------------------------------------------------------
# Tier 2. Modifiers, genre matched but not paired. Evaluative words carry style rather
# than subject, which is why they survive the contamination that ruins noun lists.
# Model-written paper prose (719,481 words) against published papers (326,659 words).
# Each entry is (term, z-scored log-odds, machine per million, human per million).
# ---------------------------------------------------------------------------
TIER2_MODIFIERS = [
    ("actually", 10.47, 1387.1, 94.9),
    ("specific", 6.86, 1387.1, 492.9),
    ("essentially", 6.71, 654.6, 79.6),
    ("predictable", 5.80, 408.6, 21.4),
    ("presumably", 5.70, 347.5, 0.0),
    ("numerical", 5.60, 850.6, 281.6),
    ("actual", 5.45, 618.5, 153.1),
    ("real", 5.33, 1406.6, 688.8),
    ("double", 5.16, 467.0, 88.8),
    ("practical", 5.15, 1066.0, 468.4),
    ("methodological", 5.00, 303.0, 15.3),
    ("structural", 4.74, 540.7, 159.2),
    ("concrete", 4.45, 355.8, 70.4),
    ("usable", 4.31, 233.5, 15.3),
    ("quantitative", 4.19, 284.9, 45.9),
    ("comparable", 4.08, 403.1, 119.4),
    ("specifically", 4.07, 763.0, 361.2),
    ("brief", 4.06, 183.5, 3.1),
    ("key", 3.98, 943.7, 502.1),
    ("likely", 3.92, 601.8, 260.2),
    ("meaningful", 3.89, 339.1, 91.8),
    ("short", 3.88, 619.9, 275.5),
    ("genuinely", 3.76, 251.6, 49.0),
    ("wrong", 3.69, 360.0, 116.3),
    ("heavy", 3.58, 230.7, 45.9),
]

# ---------------------------------------------------------------------------
# Tier 4. Real machine lean, but human authors use the same word in the same frame. Flag
# with the counter-evidence attached; never present these as machine-only.
# ---------------------------------------------------------------------------
TIER4_BOTH_SIDES_USE = {
    "consequential": "44.5 against 15.3 per million with genre matched, about 3x, but "
                     "published papers use the identical 'simple but consequential' "
                     "frame. Replace only if the sentence does not say what the "
                     "consequence is.",
    "real": "1406.6 against 688.8 per million, about 2x. Often load bearing in this "
            "reference work when contrasted with simulated.",
    "practical": "1066.0 against 468.4 per million. Standard in a paper's discussion.",
    "key": "943.7 against 502.1 per million. Usually deletable without loss.",
}

# ---------------------------------------------------------------------------
# Tier 5. Terms that lean human in BOTH the earlier technical-source comparison and the
# subject-controlled paired audit. The richer audit split the old tier: leverage,
# respectively and lastly lean model in the subject-controlled corpus; potential is tied;
# marginal was not confirmed. Those five are therefore removed rather than protected.
# Rates below are from the earlier comparison and remain descriptive, not thresholds.
# ---------------------------------------------------------------------------
TIER5_HUMAN_DISTINCTIVE = [
    ("furthermore", 318.0, 44.5),
    ("utilize", 280.6, 43.1),
    ("observe", 953.9, 308.6),
    ("propose", 1159.7, 447.5),
    ("adopt", 336.7, 51.4),
    ("aim", 411.5, 83.4),
    ("recent", 654.7, 168.2),
]

TIER5_REMOVED_AFTER_SUBJECT_CONTROL = {
    "leverage": "leans model in the subject-controlled paired corpus",
    "respectively": "leans model in the subject-controlled paired corpus",
    "lastly": "leans model in the subject-controlled paired corpus",
    "potential": "effectively tied in the subject-controlled paired corpus",
    "marginal": "not confirmed by the subject-controlled paired audit",
}

# ---------------------------------------------------------------------------
# Terms the audit could not clear: they appear in the instruction wording used to generate
# the paired corpus, or they vanish when the model was not shown the reference text. Listed
# so nobody re-derives them as findings. Flagged, not disproven.
# ---------------------------------------------------------------------------
AUDIT_FAILED_PROMPT_RESIDUE = [
    "passage", "claim", "author", "reader", "checklist", "point", "paper",
    "content", "prior", "contribution", "ordinal", "technical", "establish",
    "methodological",
]


def build_index():
    """Return term -> {tier, note, evidence} for fast lookup during a sentence scan."""
    index = {}
    for t in TIER1_SUBJECT_CONTROLLED:
        index[t] = {"tier": 1, "label": "subject-controlled machine term",
                    "evidence": "distinctive of model prose written about reference "
                                "papers, and it survives the check where the model never "
                                "saw the reference text"}
    for term, z, m, h in TIER2_MODIFIERS:
        ratio = (m / h) if h else float("inf")
        index[term] = {
            "tier": 2, "label": "machine-leaning modifier",
            "evidence": (f"{m:.0f} against {h:.0f} per million with genre matched, "
                         + ("no human uses at all" if not h else f"about {ratio:.1f}x")),
            "z": z}
    for term, note in TIER4_BOTH_SIDES_USE.items():
        index[term] = {"tier": 4, "label": "machine lean, humans use it too",
                       "evidence": note}
    return index


TERM_INDEX = build_index()
HUMAN_DISTINCTIVE = {t for t, _, _ in TIER5_HUMAN_DISTINCTIVE}


def nonempty_tiers():
    """Tiers that have at least one term in this build."""
    return sorted({e["tier"] for e in TERM_INDEX.values()})
