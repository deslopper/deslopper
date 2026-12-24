"""Generalized review findings for opaque or coined modifier phrases.

The detector proposes review targets, never automatic replacements. Coverage comes from syntax: participial and
adjectival modifiers, noun compounds, numeric/stacked modifiers and hyphenated modifier strings. Historical word
and phrase lists raise priority but do not define which spans are inspected. Exact-phrase protection is respected;
protected component words never protect a larger phrase. Human absence is weak evidence and is combined with an
unclear modifier relation, hidden agency, stacking, hyphenation or a known correction.
"""
import json
import os
import re
from collections import Counter

from .. import Artifact, register

HERE = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
DEFAULT_REF = os.path.join(HERE, "data", "artifacts", "opaque_modifier_reference.json")
WORD = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")
COUNT_LABEL = re.compile(r"\b(two|three|four|five|several)\s+(?:successive\s+)?(processes|steps|things|factors|components|stages|parts|ways)\b", re.I)
POSITIONAL = re.compile(r"\b(former|latter|the last)\b", re.I)
COLON_GLOSS = re.compile(r"\b([A-Za-z][A-Za-z -]{1,50}|(?:two|three|four|five|several)\s+\w+)\s*:\s*([a-z][^.;]{2,120})", re.I)
HYPHEN_STACK = re.compile(r"\b(?:[A-Za-z0-9]+-){1,3}[A-Za-z0-9]+(?:\s+[A-Za-z][A-Za-z0-9-]*){1,3}\b")
_NLP = None


def _parser(ctx):
    global _NLP
    if ctx.get("nlp") is not None:
        return ctx["nlp"]
    if _NLP is None:
        import spacy
        _NLP = spacy.load("en_core_web_sm", disable=["ner"])
    return _NLP

# Corrections increase review priority only. They do not define parser coverage.
HISTORY_PRIORITY = {
    "learned evidence", "paired intervention", "validated correction", "matched realized risk",
    "paired generated candidates", "mask-derived positions", "quality-gated hierarchy",
    "pre-change top-two probability gap", "active position", "candidate bank", "score validity",
    "plan-selection quality", "run protocol", "target slot", "3-action memory window",
    "settled baseline", "context envelope", "natural text accuracy", "clean token",
}


def _norm(text):
    return " ".join(w.lower().replace("-", " ") for w in WORD.findall((text or "").replace("-", " ")))


def _defined(phrase, whole):
    """Conservative evidence that this exact phrase is introduced as a term in the paper."""
    if not phrase or not whole:
        return False
    phrase_n = _norm(phrase)
    whole_n = _norm(whole)
    p_n = re.escape(phrase_n)
    if re.search(r"\b%s\s+(?:means|refers to|is defined as)\b" % p_n, whole_n, re.I):
        return True
    p = re.escape(phrase)
    patterns = [
        r"[\"']%s[\"']" % p,
        r"\b(?:called|named|termed|denoted)\s+(?:as\s+)?[\"']?%s\b" % p,
        r"\b%s\s*\([A-Z][A-Z0-9-]{1,12}\)" % p,
    ]
    return any(re.search(q, whole, re.I) for q in patterns)


def _role(tokens):
    return " ".join((getattr(t, "tag_", "") or getattr(t, "pos_", "") or "X") for t in tokens)


def _kind(tokens, root):
    modifiers = [t for t in tokens if t is not root]
    if any(getattr(t, "tag_", "") in ("VBN", "VBG") for t in modifiers):
        return "participial_modifier"
    if "-" in " ".join(getattr(t, "text", "") for t in tokens) or any("-" in getattr(t, "text", "") for t in tokens):
        return "hyphenated_modifier_stack"
    if sum(getattr(t, "dep_", "") in ("compound", "nummod") for t in modifiers) >= 2 or len(modifiers) >= 3:
        return "stacked_modifier"
    if any(getattr(t, "pos_", "") == "ADJ" or getattr(t, "dep_", "") == "amod" for t in modifiers):
        return "adjectival_modifier"
    return "noun_compound"


def extract_candidates(doc):
    """Return syntax-derived 2-to-5-word noun-phrase candidates with exact character spans."""
    out = []
    seen = set()
    for chunk in getattr(doc, "noun_chunks", ()):
        toks = [t for t in chunk if not getattr(t, "is_space", False) and getattr(t, "pos_", "") != "DET"]
        root = getattr(chunk, "root", toks[-1] if toks else None)
        if root is None or len(toks) < 2:
            continue
        # Collapse parser-separated hyphens before counting lexical units. Thus `pre - change top - two
        # probability gap` is the four-unit phrase `pre-change top-two probability gap`, not a suffix
        # that silently drops the first modifier.
        surface = re.sub(r"\s*-\s*", "-", " ".join(getattr(t, "text", "") for t in toks))
        lexical = WORD.findall(surface)
        if len(lexical) < 2:
            continue
        if len(lexical) > 5:
            lexical = lexical[-5:]
        phrase = _norm(" ".join(lexical))
        start = getattr(toks[0], "idx", 0)
        last = toks[-1]
        end = getattr(last, "idx", start) + len(getattr(last, "text", ""))
        key = (start, end, phrase)
        if key in seen:
            continue
        seen.add(key)
        out.append({"phrase": phrase, "span": surface,
                    "start": start, "end": end, "role": _role(toks), "kind": _kind(toks, root),
                    "modifier_count": max(1, len(lexical) - 1)})
    return out


@register
class OpaqueModifierArtifact(Artifact):
    name = "opaque_modifiers"
    family = "opaque or coined modifier phrases"
    library = "spaCy noun-phrase dependencies plus pre-2023 role-matched phrase reference"
    description = "reviews modifier phrases that hide an actor, operation, relation or ordinary procedure behind a compact label"
    NEEDS = {"human"}
    NEEDS_PARSER = True
    BUILD_FREE = True
    fire_z = 1.0

    def _reference(self):
        if self.data is not None:
            return self.data
        path = os.environ.get("DESLOP_OPAQUE_MODIFIER_REF", DEFAULT_REF)
        if not os.path.exists(path):
            return {"documents": 0, "tokens": 0, "phrase_role_docfreq": {}}
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    def target_for(self, finding, text, ctx):
        if finding.get("review_only"):
            return None
        return super().target_for(finding, text, ctx)

    def score(self, text, ctx):
        nlp = _parser(ctx)
        doc = nlp(text or "")
        ref = self._reference()
        counts = ref.get("phrase_role_docfreq", {})
        whole = str(ctx.get("whole_paper") or "")
        protected = {_norm(x) for x in ctx.get("protected", ()) if len(_norm(x).split()) >= 2}
        occurrences = Counter(_norm(x.get("phrase")) for x in extract_candidates(doc))
        findings = []
        for c in extract_candidates(doc):
            phrase = c["phrase"]
            if phrase in protected:
                continue
            role_key = c["role"] + "\t" + phrase
            human_docs = int(counts.get(role_key, 0))
            defined = _defined(phrase, whole)
            known = phrase in {_norm(x) for x in HISTORY_PRIORITY}
            hidden_actor = c["kind"] == "participial_modifier" and not re.search(
                r"\b%s\s+by\s+[A-Za-z]" % re.escape(phrase), text or "", re.I)
            stacked = c["kind"] in ("stacked_modifier", "hyphenated_modifier_stack")
            # Attestation in the same grammatical role or an explicit paper definition is sufficient to exempt.
            if human_docs >= 2 or defined:
                continue
            # Absence alone is weak. Require a relation concern, stack/hyphenation, or a history-backed correction.
            if not (hidden_actor or stacked or known or c["kind"] in ("adjectival_modifier", "noun_compound")):
                continue
            repeat = occurrences[phrase]
            severity = 1.0 + (0.45 if known else 0.0) + (0.30 if hidden_actor else 0.0) + \
                       (0.20 if stacked else 0.0) + (0.15 * max(0, repeat - 1))
            reasons = []
            if hidden_actor: reasons.append("participial modifier omits who performed the action")
            if stacked: reasons.append("several modifiers compress their relation to the head noun")
            if known: reasons.append("matches a direct cross-project user correction")
            if human_docs == 0: reasons.append("not attested in the same grammatical role in the pre-2023 reference")
            review_only = not known
            findings.append({
                "key": "opaque_modifier:%s:%s" % (c["kind"], phrase),
                "direction": "review_relation", "z": severity if not review_only else 0.5, "value": repeat,
                "human": {"documents_same_role": human_docs, "reference_documents": ref.get("documents", 0)},
                "span": c["span"], "start": c["start"], "end": c["end"], "role": c["role"],
                "kind": c["kind"], "paper_exact_count": len(re.findall(r"(?<![A-Za-z])" + re.escape(phrase) + r"(?![A-Za-z])", _norm(whole))),
                "defined_in_paper": defined, "repeat_in_paragraph": repeat, "reasons": reasons,
                "review_only": review_only,
                "instruction": ("Review the phrase \"%s\". %s. Identify who acted, what happened, and what relation "
                                "the modifier expresses. Keep it only if the paper defines it, it is a named or standard "
                                "technical term, or older human papers use it in the same grammatical role. Otherwise "
                                "rewrite the complete clause or sentence with paper-supported wording; do not synonym-swap."
                                % (c["span"], "; ".join(reasons))),
            })
        # Sibling constructions from the same historical class. No top-N truncation.
        for name, regex, reason in (
            ("abstract_count_label", COUNT_LABEL, "abstract count label hides the named operations"),
            ("positional_reference", POSITIONAL, "positional label forces the reader to recover the referent"),
            ("colon_label_gloss", COLON_GLOSS, "colon-led label and gloss compresses the relation into a label"),
        ):
            for m in regex.finditer(text or ""):
                findings.append({"key": "%s:%s" % (name, _norm(m.group(0))[:80]), "direction": "review_relation",
                                 "z": 2.0, "value": 1, "human": "direct user correction",
                                 "span": m.group(0), "start": m.start(), "end": m.end(), "kind": name,
                                 "reasons": [reason],
                                 "instruction": "Rewrite the complete clause so the actor, operation and relation are stated directly: %s" % reason})
        findings.sort(key=lambda f: (-float(f["z"]), f.get("start", 0), f["key"]))
        return {"distance": float(len(findings)), "findings": findings}
