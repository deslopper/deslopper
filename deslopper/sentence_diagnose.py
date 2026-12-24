#!/usr/bin/env python3
"""Per-sentence diagnosis from paired forensic discoveries and explicit editorial cues.

D1 to D9 come from model rewrites paired with human passages about identical content. D10
is a section-placement pattern measured after a maintainer identified the problem. E1 to E6 are
editorial cues learned from one worked rewrite a maintainer supplied. H1 is house style. Every
reported diagnosis carries its rule id and provenance so these evidence classes cannot be
silently mixed.

The paired discovery corpus has 794 outputs, but request types are not pooled: 137
length-matched rewrites are the primary evidence; explanation, related-work and blind
question-answer outputs are separate direction checks. A validity filter removing response
scaffolding, headings, wrappers, wrong-language output and contaminated source passages leaves
69 broad and 49 strict rewrites.
"""

import re
from collections import Counter

from .slop_terms import TERM_INDEX, HUMAN_DISTINCTIVE, nonempty_tiers

SLOP_TIERS_ALWAYS = {t for t in nonempty_tiers() if t == 4}
SLOP_TIERS_REPEATED = {t for t in nonempty_tiers() if t != 4}
from .self_sabotage import diagnose_self_sabotage, section_bucket  # noqa: F401
from .paired_discoveries import diagnose_discovered_patterns

# Nouns that name an operation or quantity rather than a thing, and so read as
# underspecified when they appear bare. Drawn from the reference papers' domain plus the
# nominalization suffixes the profiler already counts.
ABSTRACT_SUFFIXES = ("tion", "sion", "ment", "ness", "ity", "ance", "ence", "ing")
OPERATION_NOUNS = {
    "correction", "control", "estimation", "estimate", "reference", "baseline",
    "policy", "model", "error", "candidate", "action", "trajectory", "signal",
    "objective", "loss", "reward", "return", "value", "state", "observation",
    "distribution", "sample", "selection", "regret", "bound", "gap", "margin",
    "coverage", "calibration", "prediction", "inference", "training", "evaluation",
    "performance", "improvement", "correction", "adjustment", "weighting",
}
VAGUE_PREDICATE_ADJ = {
    "consequential", "important", "significant", "critical", "crucial", "essential",
    "notable", "substantial", "considerable", "relevant", "meaningful", "key",
    "central", "fundamental", "vital", "necessary", "beneficial", "problematic",
}
ATTRIBUTION_MARKERS = {"we", "our", "i", "this paper", "this work", "the experiment",
                       "the measurement", "the comparison", "the result", "the results"}
CLAIM_VERBS = {"show", "demonstrate", "suggest", "indicate", "find", "improve", "reduce",
               "increase", "outperform", "achieve", "establish", "confirm", "reveal",
               "imply", "yield", "produce", "cause", "prevent", "enable", "allow"}
RELATION_OPENERS = {
    "however", "therefore", "thus", "hence", "consequently", "moreover", "furthermore",
    "additionally", "nevertheless", "nonetheless", "conversely", "instead", "similarly",
    "likewise", "specifically", "in", "for", "by", "with", "under", "after", "before",
    "because", "since", "although", "while", "whereas", "given", "despite", "when",
}


PROVENANCE_BY_CAUSE = {
    "bare abstract noun as subject": ("E1", "maintainer-derived editorial cue"),
    "missing determiner on a singular abstract object": ("E2", "maintainer-derived editorial cue"),
    "underspecified reference": ("E3", "maintainer-derived editorial cue"),
    "stacked statements under one subordinator": ("E4", "maintainer-derived editorial cue related to D4"),
    "vague evaluative predicate": ("E5", "maintainer-derived editorial cue"),
    "rival explanation offered and not answered": ("E6", "maintainer-derived editorial cue"),
    "volunteered caveat in the wrong place": ("D10", "measured placement rule"),
    "stacked hedging": ("D10", "measured placement rule"),
    "wording that talks the contribution down": ("D10", "measured placement rule, weak effect"),
}


class Diagnosis:
    """One defect found in one sentence, with where the rule came from."""

    def __init__(self, cause, span, why, strategy, measured=None, severity=2,
                 rule_id=None, provenance=None):
        self.cause = cause
        self.span = span
        self.why = why
        self.strategy = strategy
        self.measured = measured
        self.severity = severity
        inferred = PROVENANCE_BY_CAUSE.get(cause, (None, "legacy cue, provenance not assigned"))
        if cause.startswith("machine-distinctive term"):
            inferred = ("D1", "paired lexical cue with boundary")
        elif cause.startswith("do not remove: human-distinctive term"):
            inferred = ("D1", "paired counter-evidence, do not remove")
        self.rule_id = rule_id or inferred[0]
        self.provenance = provenance or inferred[1]

    def as_dict(self):
        return {"rule_id": self.rule_id, "provenance": self.provenance,
                "root_cause": self.cause, "span": self.span, "why": self.why,
                "rewrite_strategy": self.strategy, "measured_support": self.measured,
                "severity": self.severity}


# ---------------------------------------------------------------------------
# Detectors. Each takes a spaCy sentence span plus context and returns Diagnosis objects.
# ---------------------------------------------------------------------------
def is_abstract(token):
    lemma = token.lemma_.lower()
    return lemma in OPERATION_NOUNS or lemma.endswith(ABSTRACT_SUFFIXES)


def detect_bare_abstract_noun(sent, doc_terms):
    """A noun naming an operation, used bare, where the reader cannot tell which one.

    Author's fix: correction -> statistical correction.
    """
    out = []
    for t in sent:
        if t.pos_ not in {"NOUN"} or t.dep_ not in {"nsubj", "nsubjpass", "nsubj:pass"}:
            continue
        if not is_abstract(t):
            continue
        has_det = any(c.dep_ == "det" for c in t.children)
        has_mod = any(c.dep_ in {"amod", "compound", "nmod"} for c in t.children)
        has_post = any(c.dep_ in {"prep", "case", "acl", "relcl", "acl:relcl"}
                       for c in t.children)
        if not (has_mod or has_post):
            article = "no determiner and " if not has_det else ""
            out.append(Diagnosis(
                cause="bare abstract noun as subject",
                span=t.text,
                why=(f"'{t.text}' names an operation and carries {article}no modifier, so "
                     f"the reader cannot tell which one is meant without already knowing "
                     f"the work."),
                strategy=(f"Find the modifier or post-head phrase already used elsewhere "
                          f"in the paper to identify this {t.lemma_}, and reuse it exactly. "
                          f"If the paper does not state one, add only a determiner or keep "
                          f"the phrase and ask the author. Never invent an "
                          f"identity from the topic. Restructuring that needs no new "
                          f"information is still allowed: split the sentence, move a "
                          f"clause, or delete a stock phrase."),
                measured=("the small set of published reference papers uses 12.31 prepositional attachments per 100 words "
                          "against 7.44 in machine prose, and 2.24 appositions against "
                          "1.36 in published papers, so expanding a noun is their habit"),
                severity=3))
    return out


def detect_missing_determiner(sent):
    """A singular countable noun as object with no determiner.

    Author's fix: improve executed control -> improve the control.
    """
    out = []
    for t in sent:
        if t.pos_ != "NOUN" or t.dep_ not in {"dobj", "obj", "pobj"}:
            continue
        if t.tag_ != "NN":  # singular only; plurals and mass nouns are fine bare
            continue
        if any(c.dep_ in {"det", "poss", "nummod"} for c in t.children):
            continue
        if not is_abstract(t):
            continue
        out.append(Diagnosis(
            cause="missing determiner on a singular abstract object",
            span=" ".join(w.text for w in t.subtree),
            why=(f"'{t.text}' is a singular countable noun used without 'the', 'a' or a "
                 f"possessive, which reads as a label rather than as a thing in the "
                 f"argument."),
            strategy=f"Write 'the {t.text}' or 'their {t.text}', whichever the argument means.",
            measured=None,
            severity=2))
    return out


def detect_underspecified_reference(sent):
    """A determiner plus a bare abstract head, where the head noun is missing.

    Author's fix: the reference -> the reference policy.
    """
    out = []
    for t in sent:
        if t.pos_ != "NOUN" or not is_abstract(t):
            continue
        if t.lemma_.lower() not in {"reference", "baseline", "target", "model", "method",
                                    "approach", "procedure", "estimate", "correction",
                                    "objective", "signal", "policy"}:
            continue
        if any(c.dep_ in {"compound", "amod"} for c in t.children):
            continue
        if any(c.dep_ == "det" for c in t.children):
            out.append(Diagnosis(
                cause="underspecified reference",
                span=" ".join(w.text for w in t.subtree),
                why=(f"'the {t.text}' points at something the reader is assumed to have "
                     f"in mind. The head noun is missing, so the phrase only resolves for "
                     f"someone who already knows the setup."),
                strategy=(f"Complete the phrase only with the head noun already established "
                          f"elsewhere in the paper. Quote the sentence that supplies it. If "
                          f"no such sentence exists, keep 'the {t.text}' and ask "
                          f"the author. Do not guess policy, estimator, model or method. "
                          f"Restructuring that needs no new information is still allowed: "
                          f"split the sentence, move a clause, or delete a stock phrase."),
                measured=("the small set of published reference papers uses 9.89 proper nouns per 100 words against 6.11 "
                          "in published papers, so naming the specific thing is their "
                          "habit"),
                severity=3))
    return out


SUBORDINATORS = {"when", "if", "where", "while", "as", "because", "since", "unless",
                 "whenever", "wherever", "although", "though", "whereas", "after",
                 "before", "until"}


def _conj_chain(token):
    """Return the token plus every clause coordinated with it, following the chain.

    Coordination arrives nested rather than flat: in "A, B, and C" the parser gives
    A -> conj B -> conj C, so counting direct children finds only one conjunct and
    undercounts the list by one or more.
    """
    chain, stack = [token], [token]
    while stack:
        node = stack.pop()
        for child in node.children:
            if child.dep_ == "conj" and child.pos_ in {"VERB", "AUX"}:
                chain.append(child)
                stack.append(child)
    return chain


def _subordinator_in(span_tokens):
    """Find the subordinating word introducing a clause, wherever it was attached.

    The parser does not reliably attach it as `mark` to the clause head. In the worked
    example "when" arrived as `advmod` on the second coordinated verb, four tokens away
    from the clause it introduces, which is why requiring `mark` missed the whole pattern.
    """
    for t in span_tokens:
        if t.lower_ in SUBORDINATORS and t.pos_ in {"SCONJ", "ADV", "ADP"}:
            return t.lower_
    return None


def detect_stacked_conditions(sent):
    """Two or more statements crammed under one subordinator.

    Author's fix: split into separate sentences joined by an explicit relation.
    """
    out = []
    seen = set()
    for t in sent:
        if t.dep_ != "advcl" or t.i in seen:
            continue
        chain = _conj_chain(t)
        for c in chain:
            seen.add(c.i)
        if len(chain) < 2:
            continue
        subtree = sorted({w for c in chain for w in c.subtree}, key=lambda w: w.i)
        mark = _subordinator_in(subtree)
        if mark is None:
            continue
        n = len(chain)
        heads = ", ".join(f"'{c.text}'" for c in chain)
        out.append(Diagnosis(
            cause="stacked statements under one subordinator",
            span=" ".join(w.text for w in subtree)[:170],
            why=(f"{n} separate statements hang off a single '{mark}', with verbs {heads}. "
                 f"The reader has to hold all {n} at once, and it is not clear whether they "
                 f"are joint conditions that must all hold or a list of separate findings."),
            strategy=("Split into separate sentences. Keep the first condition with the "
                      "main clause, then start a new sentence for each further statement "
                      "and mark the relation explicitly, as in '; in these scenarios, we "
                      "also find that ...' followed by 'Furthermore, we find that ...'."),
            measured=("the small set of published reference papers uses 0.155 coordinate clauses per sentence against "
                      "0.491 in machine prose and 0.282 in published papers, so they "
                      "split rather than chain"),
            severity=4))
    return out


def detect_unattributed_claim(sent, has_citation):
    """A result asserted with nothing saying who found it or what shows it.

    Author's fix: added 'we also find that' and 'we find that'.
    """
    root = next((t for t in sent if t.dep_ in {"ROOT", "root"}), None)
    if root is None or root.pos_ not in {"VERB", "AUX"}:
        return []
    if root.lemma_.lower() not in CLAIM_VERBS:
        return []
    low = sent.text.lower()
    if has_citation or any(m in low for m in ATTRIBUTION_MARKERS):
        return []
    if re.search(r"\d", sent.text):
        return []
    return [Diagnosis(
        cause="unattributed claim",
        span=sent.text[:160],
        why=(f"The sentence asserts a result through '{root.lemma_}' without saying who "
             f"found it or what shows it, so the reader cannot tell whether this is a "
             f"measurement, a citation or an assumption."),
        strategy=("Attach the claim to its evidence in the same sentence: 'we find that', "
                  "'the matched comparison shows that', 'this follows from'."),
        measured=("model prose about the small set of published reference papers used 0.069 fewer "
                  "first-person subjects per sentence than those papers did, consistent "
                  "across 54 percent of pairs"),
        severity=3)]


def detect_vague_evaluative_predicate(sent):
    """A copula plus an evaluative adjective, with the actual relation left unsaid.

    Author's fix: is consequential for -> plays an important role for.
    """
    out = []
    for t in sent:
        if t.pos_ != "ADJ" or t.lemma_.lower() not in VAGUE_PREDICATE_ADJ:
            continue
        head = t.head
        if head.lemma_ != "be" and t.dep_ not in {"acomp", "attr", "ROOT", "root"}:
            continue
        term = t.lemma_.lower()
        note = TERM_INDEX.get(term, {}).get("evidence")
        out.append(Diagnosis(
            cause="vague evaluative predicate",
            span=" ".join(w.text for w in head.subtree)[:160] if head else t.text,
            why=(f"'{t.text}' asserts that something matters without saying in what way. "
                 f"The reader learns the author's judgement and not the mechanism."),
            strategy=(f"Replace the judgement with the relation: say what it affects and "
                      f"how, as in 'plays an important role for X' or better 'changes X "
                      f"by Y'."),
            measured=note,
            severity=3))
    return out


def detect_slop_terms(sent, doc_counts, doc_total_words, tiers=None, repeated_tiers=()):
    """Vocabulary hits against the empirically scored list, with the tier attached.

    Tier 1 is gated on within-document repetition and tier 4 on absence of a stated
    consequence, both deliberately. Tier 1 came from a ranking against only 14,762 words of
    reference writing, where no score exceeded 0.71 and the order was set mostly by the
    machine side, so a single occurrence of `scale` or `reference` is not evidence. Before
    this gate the tier fired on 116 of 322 sentences in one real paper, which buries the
    strong findings.
    """
    out = []
    for t in sent:
        if not t.is_alpha:
            continue
        lemma = t.lemma_.lower()
        entry = TERM_INDEX.get(lemma)
        if entry is None:
            continue
        rep = doc_counts.get(lemma, 0)
        per_1k = 1000.0 * rep / max(1, doc_total_words)
        tier = entry["tier"]
        if tiers is not None and tier not in tiers and not (tier in repeated_tiers and rep >= 3):
            continue

        # Weak individually: require the repetition pattern before reporting at all.
        if tier == 1 and not (rep >= 4 and per_1k >= 1.0):
            continue

        rep_note = ""
        if rep >= 3:
            rep_note = (f" It appears {rep} times in this document, {per_1k:.1f} per "
                        f"thousand words, which is the repetition pattern that makes a "
                        f"rare word feel frequent.")
        sev = {1: 1, 2: 2, 3: 3, 4: 1}.get(tier, 2)
        if rep >= 3 and tier == 3:
            sev = 4
        out.append(Diagnosis(
            cause=f"machine-distinctive term, tier {tier} ({entry['label']})",
            span=t.text,
            why=f"{entry['evidence']}.{rep_note}",
            strategy=("Replace with the plain word the sentence needs, or delete it if the "
                      "sentence survives without it."
                      if tier != 4 else
                      "Keep it only if the sentence states the consequence it claims; "
                      "otherwise say what actually follows."),
            measured=None,
            severity=sev))
    return out


def detect_human_distinctive_removal_risk(sent):
    """Words a public de-slopping list would cut that this corpus shows humans use MORE."""
    out = []
    for t in sent:
        if t.is_alpha and t.lemma_.lower() in HUMAN_DISTINCTIVE:
            out.append(Diagnosis(
                cause="do not remove: human-distinctive term",
                span=t.text,
                why=(f"'{t.text}' is used MORE by human paper authors than by models in "
                     f"the paired comparison. Several public lists name it as a machine "
                     f"tell; this corpus says the opposite."),
                strategy="Leave it alone.",
                measured=None,
                severity=0))
    return out


def detect_low_prepositional_density(sent):
    """A sentence built from stacked modifiers rather than prepositional phrases."""
    words = [t for t in sent if t.is_alpha]
    if len(words) < 12:
        return []
    preps = sum(1 for t in sent if t.dep_ in {"prep", "case"})
    stacked = 0
    for chunk in sent.noun_chunks if hasattr(sent, "noun_chunks") else []:
        head = chunk.root
        npre = sum(1 for t in chunk if t.i < head.i
                   and t.dep_ in {"amod", "compound", "nmod"})
        if npre >= 2:
            stacked += 1
    rate = 100.0 * preps / len(words)
    if rate < 6.0 and stacked >= 1:
        return [Diagnosis(
            cause="information packed before the noun instead of after it",
            span=sent.text[:160],
            why=(f"{rate:.1f} prepositional attachments per 100 words in this sentence, "
                 f"with {stacked} noun phrase(s) carrying two or more stacked modifiers. "
                 f"This author averages 12.31 per 100 words."),
            strategy=("Unpack the stacked modifiers into prepositional phrases after the "
                      "head noun, as in 'instability of labels under changes in batch "
                      "size' rather than 'batch-size dependent label instability'."),
            measured=("author 12.31 against machine 7.44 prepositional attachments per "
                      "100 words, effect 1.67, separation 0.88"),
            severity=2)]
    return []


def detect_missing_relation_marker(sent, prev_sent):
    """A sentence continuing the previous topic with no stated relation."""
    if prev_sent is None:
        return []
    toks = [t for t in sent if not t.is_punct and not t.is_space]
    if not toks:
        return []
    first = toks[0]
    if first.lower_ in RELATION_OPENERS or first.pos_ in {"ADP", "SCONJ", "ADV"}:
        return []
    cur = {t.lemma_.lower() for t in sent if t.is_alpha and t.pos_ in
           {"NOUN", "PROPN", "VERB", "ADJ"}}
    prev = {t.lemma_.lower() for t in prev_sent if t.is_alpha and t.pos_ in
            {"NOUN", "PROPN", "VERB", "ADJ"}}
    if not cur or not prev:
        return []
    overlap = len(cur & prev) / len(cur | prev)
    if overlap < 0.08:
        return []
    return [Diagnosis(
        cause="no stated relation to the previous sentence",
        span=sent.text[:120],
        why=(f"This sentence shares {overlap:.0%} of its content words with the previous "
             f"one but opens with a bare subject, so the reader has to infer whether it "
             f"is a consequence, a contrast or an elaboration."),
        strategy=("Open with the relation: 'In these scenarios', 'Furthermore', 'By "
                  "contrast', 'Because of this'. This author opens 20.9 percent of "
                  "sentences with a prepositional phrase against 3.1 percent in machine "
                  "prose."),
        measured=("author 0.209 against machine 0.031 for sentences opening with a "
                  "prepositional phrase, effect 1.07"),
        severity=2)]


def detect_long_dependency(sent):
    out = []
    for t in sent:
        if t.dep_ in {"nsubj", "nsubjpass", "nsubj:pass"}:
            dist = abs(t.head.i - t.i)
            if dist >= 12:
                out.append(Diagnosis(
                    cause="subject far from its verb",
                    span=f"{t.text} ... {t.head.text}",
                    why=(f"{dist} tokens separate '{t.text}' from '{t.head.text}', so the "
                         f"reader holds the subject open across the whole span."),
                    strategy="Split the sentence, or move the intervening material after the verb.",
                    measured=("the small set of published reference papers averages 2.76 tokens between a word and its "
                              "head against 3.57 in machine prose"),
                    severity=2))
    return out


ALL_DETECTORS_DOC_LEVEL = ("bare abstract noun as subject", "underspecified reference",
                           "stacked conditions under one subordinator")


def diagnose_document(doc, has_citation_fn=None, section="unknown", raw_text=None):
    """Return a list of per-sentence results for a parsed document.

    `section` is a bucket name from self_sabotage.section_bucket(). It changes only the
    self-sabotage severities, because a volunteered caveat is correct practice in a
    discussion and a liability in an abstract. Published papers carry zero caveat markers
    in 189 abstracts and 26,461 words, which is what that rule rests on.
    """
    sents = list(doc.sents)
    words = [t for t in doc if t.is_alpha]
    doc_counts = Counter(t.lemma_.lower() for t in words)
    total = len(words)
    discovered, document_findings = diagnose_discovered_patterns(doc, raw_text=raw_text)
    results = []
    for i, sent in enumerate(sents):
        has_cite = bool(has_citation_fn(sent.text)) if has_citation_fn else \
            bool(re.search(r"Citeref|\[\d+\]|\(\d{4}\)", sent.text))

        # D1 to D9: discovered from subject-matched paired prose. These come first.
        found = [Diagnosis(d["root_cause"], d["span"], d["why"], d["rewrite_strategy"],
                           d.get("measured_support"), d["severity"],
                           rule_id=d.get("rule_id"), provenance=d.get("provenance"))
                 for d in discovered.get(i, [])]
        if i == 0:
            found += [Diagnosis(d["root_cause"], d["span"], d["why"], d["rewrite_strategy"],
                                d.get("measured_support"), d["severity"],
                                rule_id=d.get("rule_id"), provenance=d.get("provenance"))
                      for d in document_findings]

        # E1 to E5: useful editorial cues learned from a maintainer's worked example. They are
        # retained, but the report labels them honestly and never calls them corpus
        # discoveries. E4 overlaps D4; de-duplication below keeps D4 when both fire.
        found += detect_bare_abstract_noun(sent, doc_counts)
        found += detect_missing_determiner(sent)
        found += detect_underspecified_reference(sent)
        found += detect_stacked_conditions(sent)
        found += detect_vague_evaluative_predicate(sent)

        # The legacy blanket rules below are deliberately absent in the rich version:
        # - add `we find` to any claim: paired unattributed-claim difference is null;
        # - add a relation marker generally: connective deficit is contradicted;
        # - post-head preposition, long dependency, and all term tiers as universal rules:
        #   author-specific or weak when no source comparison exists.
        # Keep the cautionary both-sides-use tier, plus any other non-empty tier only when the
        # term repeats in this document (the repetition pattern that makes a rare word feel frequent).
        found += detect_slop_terms(sent, doc_counts, total, tiers=SLOP_TIERS_ALWAYS,
                                   repeated_tiers=SLOP_TIERS_REPEATED)

        nxt = sents[i + 1].text if i + 1 < len(sents) else ""
        sabotage = diagnose_self_sabotage(sent.text, section=section,
                                          next_sentence_text=nxt)
        found += [Diagnosis(d["root_cause"], d["span"], d["why"], d["rewrite_strategy"],
                            d["measured_support"], d["severity"],
                            rule_id=d.get("rule_id") or
                                    ("E6" if "rival explanation" in d["root_cause"] else "D10"),
                            provenance=d.get("provenance") or
                                       ("maintainer-derived editorial cue" if "rival explanation" in d["root_cause"]
                                        else "measured placement rule"))
                  for d in sabotage if d["severity"] > 0]
        keep_sabotage = [d for d in sabotage if d["severity"] == 0]
        keep = detect_human_distinctive_removal_risk(sent)
        keep += [Diagnosis(d["root_cause"], d["span"], d["why"], d["rewrite_strategy"],
                           d["measured_support"], 0,
                           rule_id="D10", provenance="measured placement rule")
                 for d in keep_sabotage]

        # If E4 and D4 both fire, D4 is the independently measured general rule.
        if any(d.rule_id == "D4" for d in found):
            found = [d for d in found if d.rule_id != "E4"]
        # One cause can arise twice through overlapping parse paths. Keep the stronger one.
        unique = {}
        for d in found:
            key = (d.rule_id, d.cause, d.span)
            if key not in unique or d.severity > unique[key].severity:
                unique[key] = d
        found = sorted(unique.values(), key=lambda d: (-d.severity, d.rule_id or "Z"))
        results.append({
            "index": i,
            "text": sent.text.strip(),
            "words": len([t for t in sent if t.is_alpha]),
            "diagnoses": [d.as_dict() for d in found],
            "do_not_change": [d.as_dict() for d in keep],
            "severity_total": sum(d.severity for d in found),
            "section": section,
        })
    return results
