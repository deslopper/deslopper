"""Finding normalization from the frozen IH runner."""
import re

SRC_FAMILY = {
    "sentence_roles": "argument", "argument_relations": "argument",
    "coreference": "proposition",
    "rst_discourse": "discourse", "discourse_relations": "discourse", "academic_discourse": "discourse",
    "sentence_rules": "syntax", "sentence_mood": "syntax", "openers": "syntax", "structure": "syntax",
    "punctuation": "punctuation",
    "tfidf_keyness": "lexical_term", "era_lexicon": "lexical_term", "vocabulary_contrast": "lexical_term",
    "chat_word_lists": "lexical_term", "slop_terms": "lexical_term", "user_corrections": "lexical_term",
    "function_words": "lexical_term",
    "collocations": "phrase", "human_ngram": "phrase", "opaque_modifiers": "phrase", "pos_templates": "phrase", "numeric_modifiers": "phrase",
    "quick_scan": "phrase", "self_sabotage": "phrase",
    "engine_dims": "aggregate", "function_word_delta": "aggregate",
}
GC_KEYS = {"E1", "E2", "E3"}


def _first(raw, *keys):
    if isinstance(raw, dict):
        for k in keys:
            if raw.get(k) not in (None, ""):
                return raw.get(k)
    return None


def _direction(raw):
    d = _first(raw, "human_direction", "direction", "target_direction", "move")
    if isinstance(d, str):
        d = d.lower()
        if d in ("up", "increase", "raise", "higher", "more", "add"):
            return "increase"
        if d in ("down", "decrease", "lower", "reduce", "less", "remove", "fewer"):
            return "decrease"
    return None


MARKS = {"commas": ",", "semicolons": ";", "colons": ":", "parentheses": "(", "em_dashes": "\u2014",
         "comma_then_ing": ","}
SENT = re.compile(r"[^.!?]+[.!?]")


def locate(span, draft):
    """Find a parser-tokenized span (e.g. 'training - side') in the draft; return the draft substring."""
    span = (span or "").strip()
    if not span:
        return ""
    if span in draft:
        return span
    pat = r"\s*".join(re.escape(t) for t in span.split())
    m = re.search(pat, draft)
    return m.group(0) if m else ""


def _text_direction(text):
    t = (text or "").lower()
    if "raise it" in t or "increase it" in t:
        return "increase"
    if "reduce it" in t or "lower it" in t:
        return "decrease"
    return None


def _concrete_span(src, f, raw, draft):
    key = str(f.get("key") or "")
    base = key.split(":")[0]
    if SRC_FAMILY.get(src) == "lexical_term" or src in ("collocations", "human_ngram"):
        m = re.search(r"(?<![A-Za-z])" + re.escape(base) + r"(?![A-Za-z])", draft, re.I) if base else None
        if m:
            return m.group(0)
    s = locate(str(_first(raw, "span", "sentence", "match") or ""), draft)
    if s:
        return s
    q = re.search(r'"([^"]{3,200})"', str(f.get("text") or ""))  # quoted local span in a target description
    if q:
        s = locate(q.group(1), draft)
        if s:
            return s
    stem = re.sub(r"_per_100w$", "", base)
    if src == "punctuation" and stem in MARKS:
        for sent in SENT.findall(draft):
            if MARKS[stem] in sent:
                return sent.strip()
    if base in ("sentence_length_mean", "sentence_length_sd"):
        sents = [s.strip() for s in SENT.findall(draft)]
        if sents:
            return max(sents, key=len)
    return ""


def normalize(packet, draft):
    """Map packet findings into contract families/fields; keep every raw field and record gaps."""
    out, gaps = [], []
    for fid, f in sorted((packet.get("findings") or {}).items()):
        src = str(f.get("source", "")).split(":")[0]
        fam = SRC_FAMILY.get(src)
        if src == "sentence_rules" and str(f.get("key") or "").split(":")[0] in GC_KEYS:
            fam = "proposition"
        if src == "punctuation" and str(f.get("key") or "").startswith("sentence_length"):
            fam = "syntax"
        raw = f.get("raw") if isinstance(f.get("raw"), dict) else {}
        span = _concrete_span(src, f, raw, draft)
        if fam is None:
            fam = "aggregate"; gaps.append((fid, "unmapped source %s treated as aggregate" % src))
        if fam not in ("aggregate", "proposition", "argument", "discourse") and not span:
            # no locatable concrete span on this draft: corroboration only
            gaps.append((fid, "span not locatable on current draft; aggregate"))
            fam = "aggregate"
        review_only = bool(raw.get("review_only"))
        row = {"id": str(fid), "family": fam, "source": f.get("source"), "key": f.get("key"),
               "kind": f.get("kind"), "status": f.get("status") or ("author_review" if review_only else None),
               "disposition_reason": f.get("disposition_reason") or ("syntax-derived phrase requires contextual relation review" if review_only else None),
               "evidence_strength": f.get("evidence_strength"),
               "anchor": f.get("anchor"), "text": f.get("text"), "span": span, "raw": raw}
        if fam == "lexical_term":
            row["term"] = str(_first(raw, "term", "word", "lemma") or span or f.get("key") or "")
            row["pos"] = _first(raw, "pos", "upos", "tag")
            row["frame"] = _first(raw, "frame", "context_frame")
            row["attested_alternatives"] = _first(raw, "alternatives", "attested_alternatives", "replacements")
        elif fam in ("syntax", "punctuation"):
            row["human_direction"] = _direction(raw) or _text_direction(f.get("text"))
            if fam == "punctuation":
                stem = re.sub(r"_per_100w$", "", str(f.get("key") or "").split(":")[0])
                row["mark"] = str(_first(raw, "mark", "char", "punct") or MARKS.get(stem, ""))
            if row["human_direction"] is None:
                gaps.append((fid, "no measured human direction in raw; edits will be rejected by contract"))
        elif fam in ("discourse", "argument"):
            row["relation"] = _first(raw, "relation", "sense", "label", "role") or f.get("key")
        out.append(row)
    return out, gaps


