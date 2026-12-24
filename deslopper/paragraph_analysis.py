"""Paragraph-level diagnostics: proposition redundancy, a relation graph, and information density.

Added to the consolidated tree. These are diagnostics. They point at sentences for an
author to read; they never edit text, and their thresholds are uncalibrated defaults (listed in
DEFAULTS and settable on the command line). No result here has been validated against human
judgments.

What each part measures:

1. Propositions and redundancy. Each predicate (a verb, or a copula with its complement) becomes a
   proposition: predicate lemma, subject content lemmas, object or complement content lemmas, and
   whether it is negated. Two sentences are a redundancy pair when their content-lemma sets overlap
   strongly (Jaccard index at or above `redundancy_jaccard`) or when they state the same
   proposition (same predicate and negation, overlapping subject and object). Pairs in different
   paragraphs are reported separately, because restating an idea in a later paragraph is the
   cross-paragraph repetition the project's forensic analysis found in model drafts.
2. Relation graph. Nodes are sentences. Edges are (a) an explicit inter-sentence connective at the
   start of a sentence, labelled with its PDTB-style sense from the existing lexicon
   (parser_features.PDTB_CONNECTIVES); (b) entity continuation, where adjacent sentences share a
   noun lemma; (c) redundancy pairs. Sentences that make a claim (a claim verb from
   parser_features.CLAIM_VERBS) and sentences that carry evidence (a number, citation, or figure,
   table or section reference) are marked, and a claim with no evidence sentence in its paragraph
   is reported. Adjacent pairs with no explicit connective are counted as unmarked; this is where
   an implicit discourse relation would sit. Classifying implicit relations needs a trained model
   that is not in the environment, so they are counted, not labelled.
3. Argument frames. For every predicate, the dependency pattern of its arguments (for example
   `nsubj-V-dobj` or `nsubjpass-V` without an agent). This is dependency-based, not PropBank
   semantic role labelling.
4. Information density. Per sentence: content words, lexical density (content words over words),
   new content lemmas (not seen earlier in the document), and specific items (numbers, citations,
   named entities). A sentence is flagged as low-information when it adds few new content lemmas,
   or restates an earlier sentence, or opens with a summary or restatement connective.
5. Density-raising recommendations (the requested opposite of length compression). For each
   low-information sentence the module recommends deleting it or merging it into the sentence it
   restates, and runs the preservation contract's `delete_sentence` claim-set check on the whole
   document to report whether the deletion would keep every name, number, operator and enough
   content elsewhere. The recommendation is never applied automatically, and passing the check is
   not evidence that the deletion improves the text.

Redundancy has three separate channels: lexical (content-lemma overlap), proposition (same
dependency proposition, parsed path only) and semantic embedding (cosine of cached
sentence-transformers vectors). When the embedding model is not cached, that channel is null with a
reason; it is never folded into the lexical count. Graph measures from NetworkX (density,
components, degrees, clustering, longest explicit-connective path) are added when NetworkX is
installed. Trained analyses that cannot run here are listed in every result under
`unavailable_analyses`.

Two input paths, so the analysis also runs without a parser:
* spaCy (preferred): lemmas, parts of speech, dependencies and entities from the parser tier.
* simple: regular-expression tokens and suffix stems from the preservation contract. Argument
  frames and entity counts are unavailable (null with a reason) on this path.
"""
import re
from collections import Counter, defaultdict

from . import preservation_contract as pc
from .features_v5 import CITATION_PATTERNS, NUMBER_RE
from .parser_features import CLAIM_VERBS, PDTB_CONNECTIVES

VERSION = "paragraph_analysis_v2"

DEFAULTS = {
    "redundancy_jaccard": 0.5,          # content-lemma Jaccard for a redundancy pair
    "min_content_lemmas": 4,            # both sentences need this many content lemmas
    "proposition_arg_jaccard": 0.5,     # subject and object overlap for a repeated proposition
    "low_new_share": 0.25,              # new-content share below this is low information
    "restate_max_new": 2,               # a restating sentence adds at most this many new lemmas
    "embedding_cosine": 0.85,           # sentence-embedding cosine for an embedding redundancy pair
}
EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"

# Trained analyses that the request asked for and that cannot run with the installed packages and
# cached models. They are reported in every structure result so that their absence is visible.
UNAVAILABLE_ANALYSES = {
    "implicit_discourse_relation_labels": "needs a trained PDTB-3 implicit relation classifier (for example DiscoPy or a "
                                          "RoBERTa PDTB model); not installed. Unmarked adjacent pairs are counted instead",
    "explicit_connective_sense_disambiguation": "needs a connective disambiguation classifier; not installed. Senses come "
                                                "from the first sense listed in the lexicon",
    "rst_discourse_tree": "needs an RST parser (for example isanlp_rst or DMRST); not installed",
    "argument_support_attack_edges": "needs an argument-mining model; not installed. Claim and evidence cues are used",
    "argument_component_labels": "needs an argument-component classifier; not installed",
    "genre_moves": "needs a rhetorical-move classifier or annotated data; none verified",
    "propbank_semantic_roles": "needs an SRL model; not installed. Dependency argument frames are reported instead",
    "hedge_cue_classifier": "needs a trained hedge-cue classifier; not installed. Rule-based hedges exist in the check",
    "speech_act_classifier": "needs a dialogue-act model; not installed",
    "politeness_strategies": "needs ConvoKit; not installed",
    "within_document_contradiction": "needs a cached NLI model; not cached on the test machines",
}
# Cue words for node attributes, all taken from the existing contingency list.
CAUSE_CUES = ["because of this", "for this reason", "as a result", "because", "therefore", "thus", "hence",
              "consequently", "accordingly", "so that", "in order to"]
CONDITION_CUES = ["on condition that", "provided that", "if", "unless", "otherwise"]
CONTENT_POS = {"NOUN", "PROPN", "VERB", "ADJ", "ADV"}
NOUN_POS = {"NOUN", "PROPN"}
SUBJ_DEPS = {"nsubj", "nsubjpass", "csubj", "csubjpass", "expl"}
OBJ_DEPS = {"dobj", "obj", "attr", "acomp", "oprd", "dative", "xcomp", "ccomp", "pobj"}
PRED_DEPS = {"ROOT", "conj", "ccomp", "xcomp", "advcl", "relcl", "acl", "pcomp"}

# Subordinators open a clause inside the sentence; at sentence start they do not relate the
# sentence to the previous one. Taken from the existing PDTB-style lexicon, not a new list.
SUBORDINATORS = {"because", "since", "if", "unless", "provided that", "so that", "in order to",
                 "on condition that", "although", "though", "whereas", "while", "before", "after",
                 "once", "until", "when", "as soon as"}
# Expansion connectives that restate or summarize, a subset of the existing expansion list.
RESTATEMENT = {"in other words", "that is", "overall", "in summary", "in conclusion", "namely"}
EVIDENCE_REF = re.compile(r"\b(?:Fig(?:ure)?s?\.?|Tables?|Sections?|Appendix|Eq(?:uation)?s?\.?)\s*~?\(?[A-Z0-9]",
                          re.I)
TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z\-']*")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[\(\\])")

# Minimal function-word list for the simple path only (no parser, no NLTK stopwords).
_FUNCTION = set("""a an the and or nor but so yet for of in on at to from by with without within into onto
over under about above below between among through during before after since until while as than then
this that these those it its it's they them their there here we our us you your he she his her i me my
is are was were be been being am do does did done have has had having can could may might must shall
should will would not no also very more most less least such each every any some all both either neither
which who whom whose what when where why how if whether because although though however thus therefore
hence just only even still again further one ones other another same own""".split())

CONNECTIVE_SENSE = {}
for _sense, _words in PDTB_CONNECTIVES.items():
    for _w in _words:
        CONNECTIVE_SENSE.setdefault(_w, _sense)
_CONNECTIVES_BY_LENGTH = sorted(CONNECTIVE_SENSE, key=lambda w: -len(w))


def _jaccard(a, b):
    return len(a & b) / len(a | b) if (a or b) else 0.0


def _is_citation_or_number(text):
    return any(p.search(text) for p in CITATION_PATTERNS) or bool(NUMBER_RE.search(text))


# --------------------------------------------------------------------------------------------
# Sentence records. Each token: dict(text, lemma, pos, dep, head, ent) with head an index into the
# sentence's token list. pos/dep/head are None on the simple path.
# --------------------------------------------------------------------------------------------

def split_paragraphs(text):
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def records_simple(text):
    out = []
    for pi, para in enumerate(split_paragraphs(text)):
        for s in _SENT_SPLIT.split(re.sub(r"\s+", " ", para)):
            s = s.strip()
            if not s:
                continue
            toks = []
            for m in TOKEN_RE.finditer(s):
                w = m.group(0)
                low = w.lower()
                content = low not in _FUNCTION and len(low) >= 3
                toks.append({"text": w, "lemma": pc.stem(low), "pos": "X" if content else "FUNC",
                             "dep": None, "head": None, "ent": False})
            out.append({"paragraph": pi, "text": s, "tokens": toks, "parsed": False})
    return out


def records_spacy(text, nlp):
    out = []
    for pi, para in enumerate(split_paragraphs(text)):
        doc = nlp(re.sub(r"\s+", " ", para))
        for sent in doc.sents:
            s = sent.text.strip()
            if not s:
                continue
            base = sent.start
            ents = {t.i for e in sent.ents for t in e}
            toks = [{"text": t.text, "lemma": t.lemma_.lower(), "pos": t.pos_, "dep": t.dep_,
                     "head": t.head.i - base, "ent": t.i in ents, "alpha": t.is_alpha}
                    for t in sent]
            out.append({"paragraph": pi, "text": s, "tokens": toks, "parsed": True})
    return out


def content_lemmas(rec):
    if rec["parsed"]:
        return {t["lemma"] for t in rec["tokens"] if t.get("alpha") and t["pos"] in CONTENT_POS}
    return {t["lemma"] for t in rec["tokens"] if t["pos"] == "X"}


def noun_lemmas(rec):
    if rec["parsed"]:
        return {t["lemma"] for t in rec["tokens"] if t.get("alpha") and t["pos"] in NOUN_POS}
    return content_lemmas(rec)


# --------------------------------------------------------------------------------------------
# Propositions and argument frames (parsed path only)
# --------------------------------------------------------------------------------------------

def propositions(rec):
    if not rec["parsed"]:
        return None
    toks = rec["tokens"]
    kids = defaultdict(list)
    for i, t in enumerate(toks):
        if t["head"] != i:
            kids[t["head"]].append(i)

    def span_lemmas(i, depth=0):
        out = set()
        if toks[i].get("alpha") and toks[i]["pos"] in CONTENT_POS:
            out.add(toks[i]["lemma"])
        if depth < 3:
            for k in kids[i]:
                if toks[k]["dep"] in {"compound", "amod", "nmod", "poss", "prep", "pobj", "conj", "appos"}:
                    out |= span_lemmas(k, depth + 1)
        return out

    props = []
    for i, t in enumerate(toks):
        if t["pos"] not in {"VERB", "AUX"} or t["dep"] not in PRED_DEPS:
            continue
        if t["pos"] == "AUX" and not any(toks[k]["dep"] in {"attr", "acomp"} for k in kids[i]):
            continue
        subj, obj, deps, neg, agent = set(), set(), [], False, False
        for k in kids[i]:
            d = toks[k]["dep"]
            if d in SUBJ_DEPS:
                subj |= span_lemmas(k)
                deps.append(d)
            elif d in OBJ_DEPS - {"pobj"}:
                obj |= span_lemmas(k)
                deps.append(d)
            elif d == "prep":
                for g in kids[k]:
                    if toks[g]["dep"] == "pobj":
                        obj |= span_lemmas(g)
            elif d == "agent":
                agent = True
                deps.append("agent")
            elif d == "neg":
                neg = True
        subj_deps = [d for d in deps if d in SUBJ_DEPS]
        frame = "-".join(subj_deps + ["V"] + sorted(d for d in deps if d not in SUBJ_DEPS))
        props.append({"predicate": t["lemma"], "subject": sorted(subj), "object": sorted(obj),
                      "negated": neg, "frame": frame,
                      "passive_without_agent": ("nsubjpass" in deps or "csubjpass" in deps) and not agent})
    return props


def _same_proposition(p, q, thr):
    if p["predicate"] != q["predicate"] or p["negated"] != q["negated"]:
        return False
    if not (p["subject"] and q["subject"] and p["object"] and q["object"]):
        return False
    return (_jaccard(set(p["subject"]), set(q["subject"])) >= thr and
            _jaccard(set(p["object"]), set(q["object"])) >= thr)


# --------------------------------------------------------------------------------------------
# Analyses
# --------------------------------------------------------------------------------------------

def leading_connective(text):
    low = re.sub(r"^[^A-Za-z]+", "", text).lower()
    for c in _CONNECTIVES_BY_LENGTH:
        if low.startswith(c) and (len(low) == len(c) or not low[len(c)].isalpha()):
            return c
    return None


def redundancy(recs, cfg):
    lem = [content_lemmas(r) for r in recs]
    props = [propositions(r) for r in recs]
    pairs = []
    for j in range(len(recs)):
        for i in range(j):
            if len(lem[i]) < cfg["min_content_lemmas"] or len(lem[j]) < cfg["min_content_lemmas"]:
                continue
            jac = _jaccard(lem[i], lem[j])
            shared_prop = None
            if props[i] and props[j]:
                for p in props[i]:
                    for q in props[j]:
                        if _same_proposition(p, q, cfg["proposition_arg_jaccard"]):
                            shared_prop = p["predicate"]
                            break
                    if shared_prop:
                        break
            if jac >= cfg["redundancy_jaccard"] or shared_prop:
                kind = ("lexical_and_proposition" if jac >= cfg["redundancy_jaccard"] and shared_prop else
                        "lexical" if jac >= cfg["redundancy_jaccard"] else "proposition")
                pairs.append({"earlier": i, "later": j, "jaccard": round(jac, 3), "kind": kind,
                              "same_proposition": shared_prop,
                              "cross_paragraph": recs[i]["paragraph"] != recs[j]["paragraph"]})
    n = len(recs)
    restating = {p["later"] for p in pairs}
    all_props = [p for ps in props if ps for p in ps]
    keyed = Counter((p["predicate"], tuple(p["subject"]), tuple(p["object"]), p["negated"])
                    for p in all_props if p["subject"] or p["object"])
    summary = {
        "redundancy_pairs": len(pairs),
        "redundancy_pairs_cross_paragraph": sum(1 for p in pairs if p["cross_paragraph"]),
        "redundancy_lexical_pairs": sum(1 for p in pairs if p["kind"] != "proposition"),
        "redundancy_proposition_pairs": sum(1 for p in pairs if p["kind"] != "lexical"),
        "redundancy_restating_sentence_share": round(len(restating) / n, 4) if n else None,
        "proposition_count": len(all_props) if any(x is not None for x in props) else None,
        "proposition_exact_repeat_share": (round(sum(c for c in keyed.values() if c > 1) / sum(keyed.values()), 4)
                                           if keyed else None),
    }
    return pairs, summary, props


def embedding_redundancy(recs, cfg, encoder=None):
    """Sentence pairs whose embedding cosine reaches cfg['embedding_cosine'].

    Separate from the lexical and proposition channels. Uses a cached sentence-transformers model
    (local files only, nothing downloaded) unless `encoder` is supplied (a callable returning one
    unit-normalized vector per sentence). Unavailable means null values and a stated reason, never
    zero pairs.
    """
    if encoder is None:
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(EMBEDDING_MODEL, device="cpu", local_files_only=True)
        except Exception as exc:  # noqa: BLE001
            return None, {"redundancy_embedding_pairs": None,
                          "redundancy_embedding_status": "unavailable: %s not loadable (%s)"
                                                         % (EMBEDDING_MODEL, type(exc).__name__)}

        def encoder(texts):
            return [list(map(float, v)) for v in model.encode(texts, normalize_embeddings=True)]
    vecs = encoder([r["text"] for r in recs])
    pairs = []
    for j in range(len(recs)):
        for i in range(j):
            cos = sum(a * b for a, b in zip(vecs[i], vecs[j]))
            if cos >= cfg["embedding_cosine"]:
                pairs.append({"earlier": i, "later": j, "cosine": round(cos, 4),
                              "cross_paragraph": recs[i]["paragraph"] != recs[j]["paragraph"]})
    return pairs, {"redundancy_embedding_pairs": len(pairs),
                   "redundancy_embedding_pairs_cross_paragraph": sum(1 for p in pairs if p["cross_paragraph"]),
                   "redundancy_embedding_status": "ok"}


def _has_cue(text, cues):
    low = " " + re.sub(r"\s+", " ", text.lower()) + " "
    return [c for c in cues if re.search(r"(?<![a-z])%s(?![a-z])" % re.escape(c), low)]


def sentence_cues(recs, claims, evidence):
    out = []
    for i, r in enumerate(recs):
        out.append({"index": i, "claim": i in claims, "evidence": i in evidence,
                    "cause": _has_cue(r["text"], CAUSE_CUES), "condition": _has_cue(r["text"], CONDITION_CUES),
                    "reference": bool(EVIDENCE_REF.search(r["text"]) or any(p.search(r["text"]) for p in CITATION_PATTERNS))})
    return out


def networkx_summary(n, edges):
    """Graph measures from NetworkX. Null with a reason when NetworkX is not installed."""
    keys = ("nx_density", "nx_weak_components", "nx_mean_degree", "nx_max_degree", "nx_average_clustering",
            "nx_longest_explicit_path")
    try:
        import networkx as nx
    except ImportError:
        return dict({k: None for k in keys}, nx_status="unavailable: networkx not installed")
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    for e in edges:
        G.add_edge(e["from"], e["to"], type=e["type"])
    E = nx.DiGraph()
    E.add_nodes_from(range(n))
    E.add_edges_from((e["from"], e["to"]) for e in edges if e["type"] == "explicit")
    U = G.to_undirected()
    deg = [d for _, d in U.degree()]
    return {"nx_density": round(nx.density(G), 4) if n > 1 else None,
            "nx_weak_components": nx.number_weakly_connected_components(G) if n else None,
            "nx_mean_degree": round(sum(deg) / n, 4) if n else None,
            "nx_max_degree": max(deg) if deg else None,
            "nx_average_clustering": round(nx.average_clustering(U), 4) if n else None,
            "nx_longest_explicit_path": nx.dag_longest_path_length(E) if n else None,
            "nx_status": "ok: networkx %s" % nx.__version__}


def relation_graph(recs, pairs):
    n = len(recs)
    edges = []
    sense = []
    for j in range(n):
        c = leading_connective(recs[j]["text"])
        intra = c in SUBORDINATORS if c else False
        if c and recs[j]["parsed"]:
            first = next((t for t in recs[j]["tokens"] if t.get("alpha")), None)
            intra = bool(first and first["dep"] == "mark")
        s = None
        if c and not intra and j > 0:
            s = "restatement" if c in RESTATEMENT else CONNECTIVE_SENSE[c]
            edges.append({"from": j - 1, "to": j, "type": "explicit", "sense": s, "connective": c})
        sense.append(s)
    nouns = [noun_lemmas(r) for r in recs]
    unmarked, continued = [], 0
    for j in range(1, n):
        same_para = recs[j]["paragraph"] == recs[j - 1]["paragraph"]
        if sense[j] is None:
            shared = nouns[j] & nouns[j - 1]
            if shared:
                edges.append({"from": j - 1, "to": j, "type": "entity_continuation", "shared": sorted(shared)[:5]})
                continued += 1
            if same_para:
                unmarked.append(j)
    for p in pairs:
        edges.append({"from": p["earlier"], "to": p["later"], "type": "redundancy"})

    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for e in edges:
        a, b = find(e["from"]), find(e["to"])
        if a != b:
            parent[a] = b
    comp = Counter(find(i) for i in range(n))
    touched = {e["from"] for e in edges} | {e["to"] for e in edges}

    claims, evidence = [], []
    for i, r in enumerate(recs):
        if r["parsed"]:
            is_claim = any(t["lemma"] in CLAIM_VERBS and t["pos"] == "VERB" for t in r["tokens"])
        else:
            is_claim = any(t["lemma"] in {pc.stem(v) for v in CLAIM_VERBS} for t in r["tokens"])
        if is_claim:
            claims.append(i)
        if _is_citation_or_number(r["text"]) or EVIDENCE_REF.search(r["text"]):
            evidence.append(i)
    ev_para = {recs[i]["paragraph"] for i in evidence}
    unsupported = [i for i in claims if recs[i]["paragraph"] not in ev_para]

    longest, run = 0, 0
    for j in range(n):
        run = run + 1 if sense[j] else 0
        longest = max(longest, run)
    adjacent_same_para = sum(1 for j in range(1, n) if recs[j]["paragraph"] == recs[j - 1]["paragraph"])
    by_sense = Counter(e["sense"] for e in edges if e["type"] == "explicit")
    summary = {
        "graph_sentences": n,
        "graph_explicit_edges": sum(by_sense.values()),
        "graph_explicit_by_sense": dict(sorted(by_sense.items())),
        "graph_entity_continuation_edges": continued,
        "graph_redundancy_edges": len(pairs),
        "graph_unmarked_adjacent_share": (round(len(unmarked) / adjacent_same_para, 4)
                                          if adjacent_same_para else None),
        "graph_components": len(comp),
        "graph_largest_component_share": round(max(comp.values()) / n, 4) if n else None,
        "graph_isolated_sentences": sum(1 for i in range(n) if i not in touched),
        "graph_longest_explicit_chain": longest,
        "graph_claim_sentences": len(claims),
        "graph_evidence_sentences": len(evidence),
        "graph_claims_without_paragraph_evidence": len(unsupported),
        "implicit_relation_labels": "unavailable: no implicit discourse relation classifier in this environment",
    }
    cues = sentence_cues(recs, set(claims), set(evidence))
    summary.update({
        "graph_cause_cue_sentences": sum(1 for c in cues if c["cause"]),
        "graph_condition_cue_sentences": sum(1 for c in cues if c["condition"]),
        "graph_reference_sentences": sum(1 for c in cues if c["reference"]),
    })
    summary.update(networkx_summary(n, edges))
    return edges, summary, {"claims": claims, "evidence": evidence, "unsupported_claims": unsupported,
                            "unmarked_adjacent": unmarked, "cues": cues}


def argument_frames(props_per_sentence):
    if all(p is None for p in props_per_sentence):
        return {"frames": None, "status": "unavailable: needs the parser tier"}
    all_p = [p for ps in props_per_sentence if ps for p in ps]
    frames = Counter(p["frame"] for p in all_p)
    n = len(all_p)
    return {"frames": dict(frames.most_common(15)), "predicates": n,
            "frame_subjectless_share": round(sum(1 for p in all_p if not p["subject"]) / n, 4) if n else None,
            "frame_passive_without_agent_share": (round(sum(1 for p in all_p if p["passive_without_agent"]) / n, 4)
                                                  if n else None),
            "frame_mean_object_lemmas": round(sum(len(p["object"]) for p in all_p) / n, 3) if n else None,
            "status": "ok: dependency-based frames, not PropBank semantic roles"}


def density(recs, pairs, cfg):
    seen = set()
    restates = defaultdict(list)
    for p in pairs:
        restates[p["later"]].append(p["earlier"])
    rows = []
    for j, r in enumerate(recs):
        lem = content_lemmas(r)
        alpha = [t for t in r["tokens"] if t.get("alpha", True)]
        new = lem - seen
        seen |= lem
        specifics = len(NUMBER_RE.findall(r["text"])) + sum(1 for p in CITATION_PATTERNS
                                                            for _ in p.finditer(r["text"]))
        ents = sum(1 for t in r["tokens"] if t["ent"]) if r["parsed"] else None
        lead = leading_connective(r["text"])
        reasons = []
        share = len(new) / len(lem) if lem else None
        if len(lem) >= cfg["min_content_lemmas"] and share is not None and share < cfg["low_new_share"]:
            reasons.append("adds few new content words (%d of %d)" % (len(new), len(lem)))
        if restates[j] and len(new) <= cfg["restate_max_new"]:
            reasons.append("restates sentence %d" % restates[j][0])
        if lead in RESTATEMENT and j > 0:
            reasons.append("opens with the restatement or summary connective '%s'" % lead)
        rows.append({"index": j, "paragraph": r["paragraph"], "content_lemmas": len(lem),
                     "lexical_density": round(len(lem) / len(alpha), 3) if alpha else None,
                     "new_content_lemmas": len(new), "new_content_share": round(share, 3) if share is not None else None,
                     "numbers_and_citations": specifics, "entity_tokens": ents,
                     "restates": restates[j], "low_information": bool(reasons), "reasons": reasons,
                     "new_lemmas": sorted(new)[:12]})
    n = len(rows)
    shares = [x["new_content_share"] for x in rows if x["new_content_share"] is not None]
    summary = {
        "density_low_information_sentences": sum(1 for x in rows if x["low_information"]),
        "density_low_information_share": round(sum(1 for x in rows if x["low_information"]) / n, 4) if n else None,
        "density_new_content_share_mean": round(sum(shares) / len(shares), 4) if shares else None,
        "density_lexical_density_mean": (round(sum(x["lexical_density"] for x in rows if x["lexical_density"]) /
                                               max(1, sum(1 for x in rows if x["lexical_density"])), 4) if n else None),
        "density_numbers_and_citations_per_sentence": round(sum(x["numbers_and_citations"] for x in rows) / n, 4) if n else None,
    }
    return rows, summary


def density_recommendations(recs, rows):
    whole = " ".join(r["text"] for r in recs)
    out = []
    for x in rows:
        if not x["low_information"]:
            continue
        s = recs[x["index"]]["text"]
        cand = re.sub(r"\s+", " ", whole.replace(s, " ", 1)).strip()
        res = pc.check(whole, cand, "delete_sentence", deleted_text=s)
        passes = res["decision"] == "accept"
        if x["restates"] and passes:
            action = "delete_sentence"
            text = ("Consider deleting this sentence: it restates sentence %d. The exact deletion check passes: "
                    "every name, number and operator it holds is stated elsewhere." % x["restates"][0])
        elif x["restates"]:
            action = "merge_sentences"
            text = ("Consider merging this sentence into sentence %d and keeping only what it adds (%s). Deleting it "
                    "outright would lose: %s." % (x["restates"][0], ", ".join(x["new_lemmas"]) or "nothing new",
                                                  ", ".join(pc.rejected_categories(res))))
        elif passes:
            action = "delete_sentence"
            text = "Consider deleting or tightening this sentence; the exact deletion check passes."
        else:
            action = "rewrite_for_specificity"
            text = ("Consider replacing general wording with the specific value, condition or result this sentence "
                    "refers to. Deleting it would lose: %s." % ", ".join(pc.rejected_categories(res)))
        out.append({"index": x["index"], "sentence": s[:300], "reasons": x["reasons"], "suggested_operation": action,
                    "deletion_check": {"decision": res["decision"], "rejected_categories": pc.rejected_categories(res)},
                    "recommendation": text, "applied": False})
    return out


def _findings(recs, pairs, graph_detail, recs_density):
    f = []
    for p in pairs:
        f.append({"category": "proposition redundancy",
                  "pattern": "cross-paragraph restatement" if p["cross_paragraph"] else "same-paragraph restatement",
                  "span": recs[p["later"]]["text"][:300], "severity": "MEDIUM" if p["cross_paragraph"] else "REVIEW",
                  "note": "Restates sentence %d (content overlap %.2f%s). Keep one statement; carry any new detail into it."
                          % (p["earlier"], p["jaccard"], "; same proposition '%s'" % p["same_proposition"]
                             if p["same_proposition"] else "")})
    for i in graph_detail["unsupported_claims"]:
        f.append({"category": "claim without evidence in its paragraph", "pattern": "claim verb, no number, citation "
                  "or figure/table reference in the paragraph", "span": recs[i]["text"][:300], "severity": "REVIEW",
                  "note": "Attach the result, citation or figure that supports this claim, or state its source."})
    for r in recs_density:
        f.append({"category": "information density", "pattern": r["suggested_operation"],
                  "span": r["sentence"], "severity": "REVIEW",
                  "note": r["recommendation"] + " Not applied; read before editing."})
    return f


def analyze(text, nlp=None, encoder=None, use_embeddings=True, **overrides):
    cfg = dict(DEFAULTS, **{k: v for k, v in overrides.items() if v is not None})
    recs = records_spacy(text, nlp) if nlp is not None else records_simple(text)
    pairs, red_summary, props = redundancy(recs, cfg)
    if use_embeddings:
        emb_pairs, emb_summary = embedding_redundancy(recs, cfg, encoder=encoder)
    else:
        emb_pairs, emb_summary = None, {"redundancy_embedding_pairs": None,
                                        "redundancy_embedding_status": "unavailable: disabled (--no-embeddings)"}
    red_summary.update(emb_summary)
    edges, graph_summary, graph_detail = relation_graph(recs, pairs)
    frames = argument_frames(props)
    rows, dens_summary = density(recs, pairs, cfg)
    recs_density = density_recommendations(recs, rows)

    from . import academic_discourse as ad
    acad = ad.analyse(text, nlp=nlp, section="unknown")
    acad_findings = []
    # Paragraph unity, transitions, template runs and rhetorical frames become edit targets only through the
    # corpus-built academic_discourse artifact, which checks their measured direction first.
    for item in acad["terms_before_definition"]:
        acad_findings.append({"category": "term before definition", "pattern": item["term"],
                              "span": item["term"], "severity": "MEDIUM",
                              "note": "Move the existing definition '%s' to the first use. Add no information." % item["expansion"]})
    for item in acad["inconsistent_definitions"]:
        acad_findings.append({"category": "inconsistent terminology", "pattern": item["term"],
                              "span": item["term"], "severity": "MEDIUM",
                              "note": "Use one paper-defined expansion consistently. Do not merge different concepts."})
    acad_summary = {"academic_" + k: v for k, v in acad["metrics"].items()}
    return {
        "analysis": VERSION, "path": "spacy" if nlp is not None else "simple", "settings": cfg,
        "status_note": "Diagnostics with uncalibrated default thresholds; not validated against human judgments.",
        "n_paragraphs": len({r["paragraph"] for r in recs}), "n_sentences": len(recs),
        "summary": dict(red_summary, **graph_summary, **dens_summary, **acad_summary,
                        **{k: v for k, v in frames.items() if k != "frames"}),
        "argument_frames": frames.get("frames"),
        "redundancy_pairs": pairs,
        "embedding_redundancy_pairs": emb_pairs,
        "relation_edges": edges,
        "sentence_cues": graph_detail["cues"],
        "unavailable_analyses": dict(UNAVAILABLE_ANALYSES, **({} if emb_pairs is not None else {
            "embedding_redundancy": emb_summary["redundancy_embedding_status"]})),
        "claims": graph_detail["claims"], "evidence_sentences": graph_detail["evidence"],
        "claims_without_paragraph_evidence": graph_detail["unsupported_claims"],
        "unmarked_adjacent_sentences": graph_detail["unmarked_adjacent"],
        "sentence_density": rows,
        "density_recommendations": recs_density,
        "findings": _findings(recs, pairs, graph_detail, recs_density) + acad_findings,
        "academic_discourse": acad,
        "sentences": [{"index": i, "paragraph": r["paragraph"], "text": r["text"]} for i, r in enumerate(recs)],
    }


def main(argv=None):
    import argparse
    import json
    import os
    from . import extract
    ap = argparse.ArgumentParser(prog="deslop structure",
                                 description="Proposition redundancy, relation graph and information density")
    ap.add_argument("path")
    ap.add_argument("--parser", choices=["auto", "spacy", "simple"], default="auto",
                    help="auto uses spaCy en_core_web_trf when it loads, otherwise the simple path")
    ap.add_argument("--spacy-model", default="en_core_web_trf")
    ap.add_argument("--json", metavar="OUT")
    ap.add_argument("--top", type=int, default=15, help="findings to print")
    ap.add_argument("--pdf-filter", choices=["draft", "corpus", "all"], default="draft")
    ap.add_argument("--no-embeddings", action="store_true", help="skip the sentence-embedding redundancy channel")
    for k, v in DEFAULTS.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=None, help="default %s" % v)
    a = ap.parse_args(argv)
    if a.json and os.path.exists(a.json):
        raise FileExistsError(17, "output exists", a.json)
    nlp, note = None, None
    if a.parser in ("auto", "spacy"):
        try:
            import spacy
            nlp = spacy.load(a.spacy_model)
        except Exception as exc:  # noqa: BLE001
            if a.parser == "spacy":
                print("spaCy model unavailable: %r" % (exc,))
                return 2
            note = "spaCy unavailable (%s); used the simple path" % type(exc).__name__
    if os.path.splitext(a.path)[1].lower() in (".txt", ".md", ".markdown"):
        with open(a.path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        if os.path.splitext(a.path)[1].lower() != ".txt":
            text = extract.strip_markdown(text)[0]
    else:
        text = extract.load(a.path, pdf_filter_mode=a.pdf_filter)[0]
    res = analyze(text, nlp=nlp, use_embeddings=not a.no_embeddings, **{k: getattr(a, k) for k in DEFAULTS})
    if note:
        res["path_note"] = note
    s = res["summary"]
    print("%d sentences in %d paragraphs (%s path)" % (res["n_sentences"], res["n_paragraphs"], res["path"]))
    print("redundancy pairs: %d (%d across paragraphs; %d lexical, %d same proposition); restating-sentence share %s"
          % (s["redundancy_pairs"], s["redundancy_pairs_cross_paragraph"], s["redundancy_lexical_pairs"],
             s["redundancy_proposition_pairs"], s["redundancy_restating_sentence_share"]))
    print("embedding redundancy: %s pairs (%s)" % (s["redundancy_embedding_pairs"], s["redundancy_embedding_status"]))
    print("relations: %d explicit %s; %d entity continuations; unmarked adjacent share %s; components %d"
          % (s["graph_explicit_edges"], s["graph_explicit_by_sense"], s["graph_entity_continuation_edges"],
             s["graph_unmarked_adjacent_share"], s["graph_components"]))
    print("claims: %d; evidence sentences: %d; claims without evidence in their paragraph: %d"
          % (s["graph_claim_sentences"], s["graph_evidence_sentences"], s["graph_claims_without_paragraph_evidence"]))
    print("cue sentences: cause %d, condition %d, reference %d; networkx: %s"
          % (s["graph_cause_cue_sentences"], s["graph_condition_cue_sentences"], s["graph_reference_sentences"],
             s["nx_status"]))
    print("not available here: %s" % ", ".join(sorted(res["unavailable_analyses"])))
    print("low-information sentences: %d (share %s); mean new-content share %s"
          % (s["density_low_information_sentences"], s["density_low_information_share"],
             s["density_new_content_share_mean"]))
    print()
    for i, f in enumerate(res["findings"][:a.top], 1):
        print("%d. [%s] %s: %s" % (i, f["severity"], f["category"], f["pattern"]))
        print("   span: %s" % f["span"])
        print("   action: %s" % f["note"])
    print()
    print(res["status_note"])
    if a.json:
        with open(a.json, "x", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1, ensure_ascii=False)
    return 0
