"""Classical above-sentence measurements for academic prose.

The measurements use only sentence boundaries, paragraph boundaries, lexical overlap,
regular expressions, and an optional spaCy parse. They do not assign authorship.
"""
import math
import re
from collections import Counter

from .artifacts import sentences

WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")
ACRONYM = re.compile(r"\b[A-Z][A-Z0-9-]{1,12}\b")
DEFINITION = re.compile(r"([A-Za-z][A-Za-z0-9' -]{4,100}?)\s*\(([A-Z][A-Z0-9-]{1,12})\)")
CONNECTIVE = re.compile(
    r"^(?:however|therefore|thus|instead|conversely|by contrast|in contrast|as a result|"
    r"for example|for instance|specifically|similarly|meanwhile|next|finally)\b",
    re.I,
)
GAP = re.compile(
    r"\b(?:remains? (?:unclear|unknown|unresolved)|has not been|have not been|little (?:work|attention)|"
    r"few studies|prior work (?:does not|has not)|open question|gap in)\b",
    re.I,
)
CONTRIBUTION = re.compile(
    r"\b(?:in this (?:paper|work)|we (?:propose|present|introduce|develop|show|demonstrate)|"
    r"our (?:method|approach|contribution|contributions)|the contributions? (?:are|of this work))\b",
    re.I,
)
FRAME_PATTERNS = {
    "contributions_scaffold": re.compile(r"\b(?:our contributions? are|contributions? (?:are|include)|we make (?:the )?following contributions?)\b", re.I),
    "enumeration_scaffold": re.compile(r"\b(?:first(?:ly)?|second(?:ly)?|third(?:ly)?)[,:]", re.I),
    "wrapup_scaffold": re.compile(r"\b(?:taken together|collectively,? (?:these|the)|overall,? (?:these|the)|in summary)\b", re.I),
    "binary_scaffold": re.compile(r"\bnot (?:only|merely|simply)\b.{0,100}\bbut (?:also )?\b", re.I),
    "section_scaffold": re.compile(r"\bthis section (?:presents|describes|introduces|provides|shows|discusses)\b", re.I),
}
STOP = set(
    "a an the of to in on at by for from with as and or but nor so yet if than that this these those "
    "it its is are was were be been being has have had do does did not no we our us they their he she "
    "his her which who whom whose what when where while how why can could may might must shall should "
    "will would there here into over under between through during before after above below".split()
)


def paragraphs(text):
    return [" ".join(p.split()) for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]


def content(text):
    return {w.lower() for w in WORD.findall(text) if w.lower() not in STOP and len(w) > 2}


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def cv(values):
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    if not mean:
        return None
    var = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
    return math.sqrt(var) / mean


def _fallback_skeleton(sentence):
    out = []
    for word in WORD.findall(sentence)[:12]:
        low = word.lower()
        if low in STOP:
            tag = "F"
        elif word[0].isupper():
            tag = "N"
        elif low.endswith("ing"):
            tag = "VING"
        elif low.endswith("ed"):
            tag = "VED"
        elif low.endswith("ly"):
            tag = "ADV"
        else:
            tag = "C"
        out.append(tag)
    return tuple(out[:6])


def _spacy_span_skeleton(span):
    out = []
    for token in span:
        if token.is_space or token.is_punct:
            continue
        out.append("%s:%s" % (token.pos_, token.dep_))
        if len(out) == 6:
            break
    return tuple(out)


def _spacy_skeleton(sentence, nlp):
    return _spacy_span_skeleton(nlp(sentence))


def _skeleton(sentence, nlp=None):
    if nlp is not None:
        try:
            return _spacy_skeleton(sentence, nlp)
        except Exception:
            pass
    return _fallback_skeleton(sentence)


def analyse(text, nlp=None, section="introduction"):
    pars = paragraphs(text)
    para_sents = [sentences(p) for p in pars]
    flat = [(pi, s) for pi, ss in enumerate(para_sents) for s in ss]
    sent_lengths = [len(WORD.findall(s)) for _, s in flat]
    para_lengths = [len(WORD.findall(p)) for p in pars]
    para_sent_counts = [len(ss) for ss in para_sents]

    unity = []
    for ss in para_sents:
        sets = [content(s) for s in ss]
        if len(sets) < 2:
            continue
        for i, own in enumerate(sets):
            other = set().union(*(sets[:i] + sets[i + 1:]))
            unity.append(jaccard(own, other))

    transitions = []
    abrupt = []
    for i in range(1, len(pars)):
        prev = content(para_sents[i - 1][-1] if para_sents[i - 1] else pars[i - 1])
        cur = content(para_sents[i][0] if para_sents[i] else pars[i])
        overlap = jaccard(prev, cur)
        marked = bool(CONNECTIVE.search(pars[i]))
        transitions.append({"paragraph": i + 1, "overlap": overlap, "marked": marked})
        if overlap < 0.05 and not marked:
            abrupt.append(i + 1)

    skeletons = [_fallback_skeleton(s) for _, s in flat]
    if nlp is not None:
        try:
            parsed = list(nlp(text).sents)
            if len(parsed) == len(flat):
                skeletons = [_spacy_span_skeleton(span) for span in parsed]
        except Exception:
            pass
    template_pairs = []
    for i in range(1, len(flat)):
        a, b = flat[i - 1][1], flat[i][1]
        sa, sb = skeletons[i - 1], skeletons[i]
        if len(sa) >= 4 and sa == sb:
            template_pairs.append({"first": i, "second": i + 1, "sentences": [a, b], "template": list(sa)})

    frames = []
    for name, pattern in FRAME_PATTERNS.items():
        for match in pattern.finditer(text):
            frames.append({"kind": name, "span": match.group(0), "start": match.start()})

    sent_texts = [s for _, s in flat]
    gap_pos = next((i for i, s in enumerate(sent_texts) if GAP.search(s)), None)
    contribution_pos = next((i for i, s in enumerate(sent_texts) if CONTRIBUTION.search(s)), None)
    cars_order_problem = bool(
        section.lower().startswith("intro")
        and contribution_pos is not None
        and (gap_pos is None or contribution_pos < gap_pos)
    )

    definitions = {}
    for match in DEFINITION.finditer(text):
        definitions.setdefault(match.group(2), []).append({"start": match.start(), "expansion": " ".join(match.group(1).split())})
    before_definition = []
    for acronym, defs in definitions.items():
        first_definition = min(d["start"] for d in defs)
        first_use = next((m.start() for m in ACRONYM.finditer(text) if m.group(0) == acronym), None)
        if first_use is not None and first_use < first_definition:
            before_definition.append({"term": acronym, "use": first_use, "definition": first_definition,
                                      "expansion": defs[0]["expansion"]})

    repeated_expansions = []
    for acronym, defs in definitions.items():
        variants = sorted({d["expansion"].lower() for d in defs})
        if len(variants) > 1:
            repeated_expansions.append({"term": acronym, "expansions": variants})

    n_sent = len(flat)
    frame_counts = Counter(frame["kind"] for frame in frames)
    metrics = {
        "paragraphs_per_100_sentences": 100 * len(pars) / max(1, n_sent),
        "single_sentence_paragraph_share": sum(c == 1 for c in para_sent_counts) / max(1, len(pars)),
        "paragraph_word_cv": cv(para_lengths),
        "paragraph_sentence_count_cv": cv(para_sent_counts),
        "paragraph_unity_mean": sum(unity) / len(unity) if unity else None,
        "adjacent_paragraph_overlap_mean": sum(t["overlap"] for t in transitions) / len(transitions) if transitions else None,
        "abrupt_paragraph_transition_share": len(abrupt) / max(1, len(transitions)),
        "repeated_sentence_template_share": len(template_pairs) / max(1, n_sent - 1),
        "formulaic_frame_per100_sentences": 100 * len(frames) / max(1, n_sent),
        "acronym_before_definition_per100_sentences": 100 * len(before_definition) / max(1, n_sent),
        "inconsistent_acronym_expansion_per100_sentences": 100 * len(repeated_expansions) / max(1, n_sent),
        "cars_contribution_before_gap": 1.0 if cars_order_problem else 0.0,
        "sentence_length_cv": cv(sent_lengths),
    }
    for kind in FRAME_PATTERNS:
        metrics["frame_%s_per100_sentences" % kind] = 100 * frame_counts[kind] / max(1, n_sent)
    return {
        "metrics": metrics,
        "paragraphs": len(pars),
        "sentences": n_sent,
        "abrupt_transitions": abrupt,
        "template_pairs": template_pairs,
        "frames": frames,
        "cars": {"gap_sentence": gap_pos, "contribution_sentence": contribution_pos, "order_problem": cars_order_problem},
        "terms_before_definition": before_definition,
        "inconsistent_definitions": repeated_expansions,
    }
