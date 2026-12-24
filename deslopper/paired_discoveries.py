#!/usr/bin/env python3
"""Detectors derived from paired human and model prose about identical content.

These are separate from sentence_diagnose.py's E1 to E6 editorial cues, which came from one
worked example supplied by a maintainer. Each detector here names its paired evidence and its
boundary. The module returns candidate diagnoses; it never rewrites text automatically.

Evidence bundle:
  public-safe reference artifact
  REPORT.md and DETECTION_RULE_SPEC.md
"""

import re
from collections import Counter, defaultdict

from .parser_features import CLAUSE_DEPS

RESEARCH_CHOICE = {
    "study", "investigate", "examine", "propose", "introduce", "evaluate", "compare",
    "choose", "select", "restrict", "define", "interpret", "argue", "conclude",
    "recommend", "discuss", "design", "train", "exclude", "include", "analyze",
}
INANIMATE_RESEARCH_SUBJECT = {
    "paper", "work", "study", "section", "figure", "table", "result", "finding",
    "experiment", "analysis", "method", "approach", "framework", "model",
}
LITERAL_EVIDENCE_VERBS = {"show", "report", "display", "contain", "list", "plot", "give"}

RELATIONS = {
    "contrast": {"although", "while", "whereas", "however", "nevertheless", "but", "yet"},
    "cause": {"because", "since", "therefore", "thus", "hence", "consequently"},
    "condition": {"if", "unless", "when", "whenever", "provided"},
    "purpose": {"purpose", "order"},
    "qualification": {"may", "might", "could", "likely", "possibly", "perhaps"},
    "evidence": {"show", "demonstrate", "reveal", "indicate", "suggest", "find"},
}
CEREMONIAL_COMPLEMENT_VERBS = {"ensure", "reveal", "demonstrate", "highlight", "underscore"}

EVALUATIVE_ADJECTIVES = {
    "key", "crucial", "critical", "important", "significant", "meaningful", "notable",
    "substantial", "considerable", "essential", "fundamental", "practical", "effective",
    "optimal", "ideal", "superior", "robust", "comprehensive", "novel", "pervasive",
    "diverse", "traditional", "remarkable", "impressive", "distinctive", "clear",
}
TECHNICAL_ADJECTIVES = {
    "gaussian", "binary", "multivariate", "fixed", "conditional", "marginal", "ordinal",
    "generative", "discriminative", "neural", "statistical", "empirical", "asymptotic",
    "linear", "nonlinear", "stationary", "nonstationary", "finite", "infinite",
}

# Families observed in the paired rewrites. Flag only when a paragraph uses at least three
# forms from one family, or switches away and then returns. Two words alone are often a real
# distinction and are not enough.
CONCEPT_FAMILIES = {
    "result": {"result", "finding", "outcome", "observation"},
    "study": {"study", "analysis", "investigation", "examination", "research"},
    "method": {"method", "approach", "framework", "procedure", "technique"},
    "best": {"best", "optimal", "ideal", "superior"},
    "reward": {"reward", "payoff", "return"},
    "show": {"show", "demonstrate", "reveal", "indicate", "highlight", "establish"},
    "use": {"use", "employ", "apply"},
    "inferior solution": {"inferior", "suboptimal", "poor"},
}

SCAFFOLDING = re.compile(
    r"(?ism)^\s*(?:#{1,6}\s*)?(?:here(?:'s| is)|below is|revised|rewritten|alternative "
    r"version|reworded version|rephrased version|translation|traduction|text)\b[^.!?\n]{0,80}(?:\s*:)?\s*(?:\n|$)|^\s*```|^\s*'''|^\s*\"\"\""
)
META_LABEL = re.compile(r"(?im)^\s*(?:text|rewrite|revised text|alternative version|reworded version)\s*:")


def _diag(rule_id, cause, span, why, correction, evidence, severity, provenance):
    return {
        "rule_id": rule_id,
        "root_cause": cause,
        "span": span,
        "why": why,
        "rewrite_strategy": correction,
        "measured_support": evidence,
        "severity": severity,
        "provenance": provenance,
    }


def _paragraphs(doc):
    """Map sentence indices to paragraph ids without losing hard paragraph boundaries."""
    starts = []
    pos = 0
    for i, p in enumerate(re.split(r"\n\s*\n", doc.text)):
        if p:
            at = doc.text.find(p, pos)
            starts.append((at, at + len(p), i))
            pos = at + len(p)
    mapping = {}
    for si, sent in enumerate(doc.sents):
        pid = next((i for a, b, i in starts if a <= sent.start_char < b), 0)
        mapping[si] = pid
    return mapping


def _clause_depth(token):
    depth = 0
    node = token
    guard = 0
    while node.head.i != node.i and guard < 50:
        if node.dep_ in CLAUSE_DEPS:
            depth += 1
        node = node.head
        guard += 1
    return depth


def detect_clause_accretion(sent):
    clauses = [t for t in sent if t.pos_ in {"VERB", "AUX"}
               and (t.dep_ in CLAUSE_DEPS or t.dep_ in {"ROOT", "root"})]
    words = {t.lemma_.lower() for t in sent if t.is_alpha}
    relation_types = [name for name, terms in RELATIONS.items() if words & terms]
    max_depth = max((_clause_depth(t) for t in clauses), default=0)
    if not (len(clauses) >= 3 and len(relation_types) >= 2) and max_depth < 3:
        return []
    verbs = ", ".join(t.text for t in clauses[:5])
    return [_diag(
        "D4", "several argumentative moves inside one main clause", sent.text[:180],
        f"This sentence contains {len(clauses)} clause heads ({verbs}) and marks "
        f"{len(relation_types)} relation types ({', '.join(relation_types) or 'nested'}). "
        "The paired rewrites add clauses inside each main clause even when sentence length "
        "barely changes.",
        "Give one principal argumentative move to each sentence. Split before the second "
        "independent relation, then state that relation once in the next sentence.",
        "Discovery set: clauses per T-unit +0.342 in 137 length-matched rewrites and "
        "valid source-clustered mean +0.242, interval +0.071 to +0.383. Paper holdout: "
        "-0.028 across 51 valid rewrites, only 33 percent positive, and the standalone "
        "detector fires 30 times on model text and 30 times on human text. Use only as a "
        "candidate cue until another paper holdout reproduces it.",
        1, "paired discovery, not replicated on paper holdout")]


def detect_finite_complements(sent):
    ccomps = [t for t in sent if t.dep_ == "ccomp"]
    ceremonial = [t for t in sent if t.lemma_.lower() in CEREMONIAL_COMPLEMENT_VERBS
                   and any(c.dep_ == "ccomp" for c in t.children)]
    if len(ccomps) < 2 and not ceremonial:
        return []
    return [_diag(
        "D5", "content promoted into repeated finite complement clauses",
        ", ".join(t.text for t in (ceremonial or ccomps)),
        "The sentence packages content as `verb that proposition` rather than a direct "
        "object or infinitive. This is a measured rewrite tendency, but it is useful when "
        "the proposition's truth status is the point.",
        "If the finite clause merely restates a noun phrase, restore the direct verb plus "
        "object or infinitive. Keep it when the assertion itself needs emphasis.",
        "Discovery set: finite ccomp relations +0.267 per 100 words, source-clustered "
        "interval +0.042 to +0.502. Paper holdout: -0.196 across 51 rewrites and the "
        "detector fires 6 times on each side. This is a bounded discovery cue, not a "
        "validated standalone rule.",
        1, "paired discovery with boundary, not replicated on paper holdout")]


def detect_agency(sent, repeated_in_paragraph=False):
    out = []
    for verb in sent:
        if verb.pos_ != "VERB" or verb.lemma_.lower() not in RESEARCH_CHOICE:
            continue
        subjects = [c for c in verb.children if c.dep_ in {"nsubj", "nsubjpass", "nsubj:pass"}]
        inanimate = [s for s in subjects if s.lemma_.lower() in INANIMATE_RESEARCH_SUBJECT]
        if not inanimate:
            continue
        # Literal reporting is not an author-controlled choice.
        if verb.lemma_.lower() in LITERAL_EVIDENCE_VERBS:
            continue
        subject = inanimate[0]
        sev = 3 if repeated_in_paragraph else 2
        out.append(_diag(
            "D3", "authorial action assigned to a document or evidence object",
            f"{subject.text} {verb.text}",
            f"The subject `{subject.text}` performs `{verb.text}`, an action normally chosen "
            "or interpreted by the authors. The paired rewrites transfer agency from `we` "
            "to papers, sections, studies and results without using passive voice.",
            "Use `we` when the authors chose, designed, analyzed, interpreted or recommended "
            "something. Keep a figure or result as subject only for literal display or "
            "measurement.",
            "Discovery: valid paired rewrites first-person share -0.055, interval -0.088 "
            "to -0.024; inanimate subjects +0.081; passive null. Paper holdout: first-person "
            "share -0.178 in all 51 rewrites and inanimate-subject share +0.239 in 86 "
            "percent. The specific standalone rule remains low sensitivity, 4 model "
            "hits against 3 human hits.",
            sev, "strong paired discovery with paper-holdout aggregate support"))
    return out


def detect_adjectives(sent):
    added = [t for t in sent if t.dep_ == "amod" and t.lemma_.lower() in EVALUATIVE_ADJECTIVES
             and t.lemma_.lower() not in TECHNICAL_ADJECTIVES]
    if len(added) < 2:
        return []
    return [_diag(
        "D6", "several evaluative adjectives with no technical restriction",
        ", ".join(t.text for t in added),
        "The paired rewrites add individual adjectives, but do not generally build larger "
        "modifier stacks. Each word here evaluates or decorates rather than defining a "
        "category or condition.",
        "Delete the adjective whose removal changes no factual condition. Preserve every "
        "technical restriction, such as Gaussian, binary, fixed or multivariate.",
        "Discovery: adjectival modifiers +0.677 per 100 words, source-clustered interval "
        "+0.142 to +1.242; broad stacking null. Paper holdout: +2.396 across 51 rewrites, "
        "78 percent positive; this detector fires 5 times on model text and zero on human "
        "text.",
        2, "paired discovery with paper-holdout support and a stacking boundary")]


def detect_ing_accumulation(sent):
    forms = []
    for t in sent:
        if t.tag_ != "VBG":
            continue
        progressive = any(c.lemma_ == "be" and c.dep_.startswith("aux") for c in t.children)
        if not progressive:
            forms.append(t)
    if len(forms) < 2:
        return []
    kinds = Counter(t.dep_ for t in forms)
    return [_diag(
        "D7", "non-progressive `-ing` forms accumulate in one sentence",
        ", ".join(t.text for t in forms),
        f"This sentence has {len(forms)} non-progressive `-ing` forms, parsed as "
        f"{dict(kinds)}. The total rises reliably in rewrites, but individual subtypes move "
        "differently by task, so the total is a cue and not an instruction to delete all.",
        "Restore the specific relation for a dispensable form: `which shows` for evidence, "
        "`and we use` for a separate author action, `with applications in` for a property, "
        "or `because` for a cause. Keep one clear participial clause.",
        "Discovery: total `-ing` +0.940 per 100 words in 137 length-matched rewrites, all "
        "6 paper means positive. Paper holdout: +0.092 across 51 rewrites, only 47 percent "
        "positive; standalone rule 40 model hits against 36 human hits. Subtype and "
        "request directions also disagree. Use only with a source comparison.",
        1, "paired discovery with boundary, not replicated on paper holdout")]


def detect_lexical_display(sent, doc_counts, zipf_frequency):
    candidates = []
    for t in sent:
        if t.pos_ not in {"VERB", "ADJ", "ADV"} or not t.is_alpha:
            continue
        if t.ent_type_ or t.text.isupper() or t.lemma_.lower() in TECHNICAL_ADJECTIVES:
            continue
        z = zipf_frequency(t.lemma_.lower(), "en")
        if len(t.text) >= 9 and z < 3.7 and doc_counts[t.lemma_.lower()] <= 2:
            candidates.append((t, z))
    if len(candidates) < 2:
        return []
    return [_diag(
        "D1", "cluster of long, uncommon nontechnical words",
        ", ".join(f"{t.text} ({z:.1f})" for t, z in candidates),
        "The paired rewrites consistently use longer, less frequent and more varied words. "
        "This sentence contains several such words outside proper names and technical terms. "
        "On standalone text this is a cue, not proof, because no source rewrite is available.",
        "For each marked verb, adjective or adverb, ask whether a shorter common word keeps "
        "the same distinction. Restore `use`, `show`, `find`, `give` or `study` where a "
        "ceremonial alternative adds nothing. Do not simplify technical nouns.",
        "Discovery: length-matched rewrites MTLD +29.71, mean word length +0.291 "
        "characters, common-word share -0.040, all 6 paper means agree. Paper holdout: "
        "mean word length +0.790 in all 51 rewrites, common-word share -0.085 in 50 of "
        "51, average frequency -0.185 in 48 of 51, MTLD +10.01 in 34 of 51.",
        1, "strong paragraph-level paired discovery with paper-holdout support; sentence cue")]


def detect_scaffolding(text):
    out = []
    if SCAFFOLDING.search(text) or META_LABEL.search(text):
        m = SCAFFOLDING.search(text) or META_LABEL.search(text)
        out.append(_diag(
            "D8", "assistant response scaffolding left in paper prose", m.group(0)[:100],
            "This is an interface wrapper, not part of the paper. It is common in raw rewrite "
            "outputs and must be removed before any style analysis.",
            "Delete the preface, heading, label or quote wrapper and retain only the requested "
            "prose. Restore the source paragraph boundaries.",
            "among 239 rewrite outputs: 50 prefaces, 38 Markdown headings, 32 quote wrappers, "
            "and one wrong-language translation before validity filtering",
            4, "paired artifact discovery"))
    return out


def diagnose_discovered_patterns(doc, raw_text=None):
    """Return sentence-indexed diagnoses plus document-level scaffolding findings.

    `raw_text` is required to see response headings and wrappers that Markdown extraction
    removes before parsing. If absent, the parsed text is used.
    """
    try:
        from wordfreq import zipf_frequency
    except Exception:
        zipf_frequency = lambda _w, _lang: 7.0
    sents = list(doc.sents)
    paragraph_of = _paragraphs(doc)
    doc_counts = Counter(t.lemma_.lower() for t in doc if t.is_alpha)

    # Count inanimate research agents within each paragraph so repeated shifts score higher.
    agency_per_para = Counter()
    for si, sent in enumerate(sents):
        for verb in sent:
            if verb.pos_ == "VERB" and verb.lemma_.lower() in RESEARCH_CHOICE:
                if any(c.dep_ in {"nsubj", "nsubjpass", "nsubj:pass"}
                       and c.lemma_.lower() in INANIMATE_RESEARCH_SUBJECT
                       for c in verb.children):
                    agency_per_para[paragraph_of.get(si, 0)] += 1

    by_sentence = defaultdict(list)
    for si, sent in enumerate(sents):
        by_sentence[si] += detect_clause_accretion(sent)
        by_sentence[si] += detect_finite_complements(sent)
        by_sentence[si] += detect_agency(sent, agency_per_para[paragraph_of.get(si, 0)] >= 2)
        by_sentence[si] += detect_adjectives(sent)
        by_sentence[si] += detect_ing_accumulation(sent)
        by_sentence[si] += detect_lexical_display(sent, doc_counts, zipf_frequency)
        by_sentence[si] += detect_house_style(sent)

    # Concept continuity is a paragraph-level property. Attach it to the first sentence in
    # the paragraph so it appears once rather than on every mention.
    para_sents = defaultdict(list)
    for si in range(len(sents)):
        para_sents[paragraph_of.get(si, 0)].append(si)
    for pid, indices in para_sents.items():
        lemmas = [t.lemma_.lower() for si in indices for t in sents[si]
                  if t.is_alpha and t.pos_ in {"NOUN", "VERB", "ADJ"}]
        counts = Counter(lemmas)
        for canonical, family in CONCEPT_FAMILIES.items():
            used = [w for w in family if counts[w] > 0]
            total = sum(counts[w] for w in used)
            if len(used) >= 3 and total >= 3:
                by_sentence[indices[0]].append(_diag(
                    "D2", "one local concept is named several different ways",
                    ", ".join(f"{w} ({counts[w]})" for w in used),
                    f"This paragraph uses {len(used)} heads from the `{canonical}` concept "
                    "family. The paired rewrites reduce adjacent term continuity by varying "
                    "a term that the human source deliberately repeats.",
                    "Choose the precise or formally defined head and carry it into the next "
                    "sentence. Keep other family members only where they name a real "
                    "distinction.",
                    "Discovery: adjacent overlap -0.014 in 137 length-matched rewrites and "
                    "-0.019 in valid source-clustered analysis; all 6 papers agree. Paper "
                    "holdout: -0.0059 across 51 rewrites, 35 of 51 non-positive; standalone "
                    "concept-family detector 9 model hits against 3 human hits.",
                    3, "strong paired discovery with paper-holdout direction support"))

    return by_sentence, detect_scaffolding(raw_text if raw_text is not None else doc.text)


def detect_house_style(sent):
    """Standalone literal checks from a maintainer's house style, not forensic evidence.

    Long dashes and curly quotes need no source because a maintainer has prohibited them
    regardless of who wrote the text. Colons are deliberately absent: human papers use
    legitimate colons, so decorative-colon evidence remains D9 and requires a source.
    """
    marks = []
    for label, char in [("long dash U+2014", "\u2014"),
                        ("long dash U+2013", "\u2013"),
                        ("curly left double quote", "\u201c"),
                        ("curly right double quote", "\u201d"),
                        ("curly left single quote", "\u2018"),
                        ("curly right single quote", "\u2019")]:
        n = sent.text.count(char)
        if n:
            marks.append(f"{label} x{n}")
    if not marks:
        return []
    return [_diag(
        "H1", "punctuation violates the author's standalone house style",
        ", ".join(marks),
        "This is a literal preference and does not depend on proving that a model introduced "
        "the mark. It is not evidence of machine authorship.",
        "Replace the long dash with a comma, period, colon or parentheses according to its "
        "grammatical role. Replace curly quotation marks with straight ones.",
        "house style, not a corpus measurement", 3, "standalone house style")]
