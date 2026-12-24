"""Model-based discourse detectors as artifact plugins.

Each detector loads a validated backend lazily (cached once per process) and turns its output into
concrete, meaning-preserving findings. A finding never forces a content change: it names a pattern,
gives the span, and asks the actor to revise only if the meaning is preserved. Because these register
as Artifacts with BUILD_FREE, load_artifacts() includes them and collect_artifact_findings() routes
every finding (no top-k) into the actor prompt, the style critic, candidate remeasurement and the
finding ledger. So wiring a backend here wires it end to end.

Backends (installed + validated in an isolated environment):
  RST          isanlp_rst 3.2.2, model tchewik/isanlp_rst_v3 (rstdt)
  roles       pritamdeka/BioBert-PubMed200kRCT  (biomedical-trained; treated as a review signal)
  argument    raruidol/ArgumentMining-EN-ARI-AIF-RoBERTa_L
  coreference fastcoref FCoref (biu-nlp/f-coref)
  human n-gram reference built from 3,186 paragraphs of 225 published third-party papers

Every backend is optional at runtime: if a model fails to load, score() raises and the framework
records an author_review row (collect_artifact_findings), never a crash and never a silent drop.
"""
import os
import re
import json
import math
import threading

from .. import Artifact, register, words, sentences

# ---- shared lazy model cache -------------------------------------------------
_LOCK = threading.RLock()
_CACHE = {}
_DEFAULT_CACHE = os.path.expanduser("~/.cache/deslopper")
_DEFAULT_NGRAM = os.path.join(os.path.dirname(__file__), "..", "..", "data", "artifacts",
                              "human_ngram_reference.json")


def _ensure_hf_home():
    os.environ.setdefault("HF_HOME", os.environ.get("DESLOP_HF_HOME", _DEFAULT_CACHE))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _cached(key, builder):
    with _LOCK:
        if key not in _CACHE:
            _CACHE[key] = builder()
        return _CACHE[key]


_WORD = re.compile(r"[A-Za-z]+(?:'[a-z]+)?")
_PRONOUN = {"it", "they", "them", "this", "these", "those", "that", "its", "their",
            "he", "she", "him", "her", "his", "we", "our", "us"}
# true anaphoric pronouns to flag when unresolved (demonstrative determiners like "this method"
# are excluded, since they are not anaphora and caused false positives)
_ANAPHORA = {"it", "they", "them"}
# common function / connective / stance / determiner words; used to keep the n-gram detector on
# machine connective phrasing (sequences of common glue words) and off technical content trigrams
_FUNCTION = frozenset((
    "the of a an to in is are was were be been being that this these those it its as for with by on at "
    "from we our us their they them which who whose such into within across over under through between "
    "among while when where there here then so if because since although though given due and or but not "
    "no also however therefore thus moreover furthermore additionally overall particularly importantly "
    "notably significantly rather instead both most each all any some one more than much many several "
    "various can could may might must shall should will would do does did has have had only even still "
    "yet well about upon per via i order terms respect regard light out up down off very quite"
).split())

# sentence-initial explicit discourse connectives (for connective-sense classification)
_EXPLICIT_CONN = re.compile(
    r"^\s*(however|therefore|thus|moreover|furthermore|additionally|consequently|nevertheless|"
    r"nonetheless|instead|conversely|similarly|likewise|meanwhile|subsequently|finally|hence|"
    r"accordingly|besides|specifically|namely|indeed|overall|in contrast|by contrast|as a result|"
    r"for example|for instance|in particular|in addition|on the other hand|in fact|that is)\b[,]?",
    re.I)

# broader sentence-initial discourse scaffolding openers (connectives + enumerators + wrap-ups + stance
# openers); over-signalling counts these, a recognized machine scaffolding tell
_SCAFFOLD_OPENER = re.compile(
    r"^\s*(however|therefore|thus|moreover|furthermore|additionally|consequently|nevertheless|"
    r"nonetheless|instead|conversely|similarly|likewise|meanwhile|subsequently|finally|hence|"
    r"accordingly|besides|specifically|namely|indeed|overall|in contrast|by contrast|as a result|"
    r"for example|for instance|in particular|in addition|on the other hand|in fact|that is|first|"
    r"firstly|second|secondly|third|thirdly|fourth|next|then|also|yet|still|notably|importantly|"
    r"interestingly|crucially|remarkably|unsurprisingly|collectively|together|taken together|in sum|"
    r"in summary|to summarize|critically|significantly|ultimately|in short)\b[,]?",
    re.I)

def _sense_of_marker(mk):
    """Map a predicted discourse marker (sileod) to a PDTB top-level sense, or None."""
    m = mk.strip().strip(",.").replace("_", " ").lower()
    buckets = (
        (("contrast", "conversely", "however", "although", "whereas", "comparison", "contrary",
          "other hand", "instead", "rather", "nevertheless", "nonetheless", "despite", "but "), "comparison"),
        (("because", "consequently", "result", "therefore", "thus", "hence", "since", "accordingly",
          "due to", "so that"), "contingency"),
        (("then", "next", "subsequently", "meanwhile", "immediately", "previously", "finally", "first",
          "second", "originally", "later", "afterward", "before", "after", "simultaneously", "once"), "temporal"),
        (("moreover", "furthermore", "additionally", "also", "in fact", "for example", "for instance",
          "particular", "specifically", "namely", "similarly", "likewise", "plus", "besides", "indeed",
          "notably", "overall", "addition"), "expansion"),
    )
    for words_, sense in buckets:
        if any(w in m for w in words_):
            return sense
    return None


# ============================ human n-gram reference ============================
@register
class HumanNgramArtifact(Artifact):
    name = "human_ngram"
    family = "human n-gram reference"
    library = "counting over 3,186 human paper-prose documents"
    description = ("flags three- and two-word sequences of otherwise common words that never occur in "
                   "the human academic reference, a known machine-distinctive phrasing signal")
    NEEDS = {"human"}
    BUILD_FREE = True
    fire_z = 1.0
    # a word is 'common' (not domain jargon) if it occurs at least this often in the human reference
    COMMON_MIN = 30      # a word must occur at least this often in the (~6.7M-token) human reference
    MAX_FINDINGS = 8

    def _ref(self):
        def load():
            path = os.environ.get("DESLOP_NGRAM_REF", _DEFAULT_NGRAM)
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            return {"uni": d.get("unigram", {}), "bi": d.get("bigram", {}),
                    "tri": d.get("trigram", {}), "uni_total": max(1, d.get("unigram_total", 1))}
        return _cached("ngram_ref", load)

    def score(self, text, ctx):
        ref = self._ref()
        toks = [w.lower() for w in _WORD.findall(text or "")]
        findings = []
        seen = set()
        for i in range(len(toks) - 2):
            g = toks[i:i + 3]
            if any(len(w) < 2 for w in g):          # drop single-letter tokens (math variables)
                continue
            counts = [ref["uni"].get(w, 0) for w in g]
            if min(counts) < self.COMMON_MIN:       # all three words must be common (not jargon)
                continue
            if sum(1 for w in g if w in _FUNCTION) < 2:  # a connective/glue sequence, not content
                continue
            seq = " ".join(g)
            if ref["tri"].get(seq, 0) > 0 or seq in seen:
                continue                            # attested in human writing -> not a signal
            b1 = ref["bi"].get(" ".join(g[:2]), 0)
            b2 = ref["bi"].get(" ".join(g[1:]), 0)
            if b1 < 2 or b2 < 2:                    # require a novel recombination of attested halves
                continue
            seen.add(seq)
            z = self.fire_z + math.log10(min(b1, b2) + 1.0)
            findings.append({
                "key": "rare_trigram:%s" % seq, "direction": "machine_distinctive", "z": z,
                "value": 0, "human": "absent",
                "instruction": ("The three-word sequence \"%s\" joins common words in a way that never occurs in "
                                "the human academic reference corpus, although each adjacent pair does. This is a "
                                "machine-distinctive phrasing. If it is not a fixed technical term, rephrase it "
                                "with ordinary academic wording, preserving the exact meaning." % seq),
            })
        findings.sort(key=lambda f: -f["z"])
        return {"distance": float(len(findings)), "findings": findings[:self.MAX_FINDINGS]}


# ============================ model-based coreference ============================
@register
class CoreferenceArtifact(Artifact):
    name = "coreference"
    family = "model-based coreference"
    library = "fastcoref FCoref (biu-nlp/f-coref)"
    description = ("flags referential habits of machine text: the same full noun phrase repeated for one "
                   "entity where a human would pronominalise, and pronouns with no clear antecedent")
    BUILD_FREE = True
    fire_z = 1.0
    REPEAT_MIN = 3  # same full NP repeated this many times for one entity -> flag

    def _model(self):
        def build():
            _ensure_hf_home()
            from fastcoref import FCoref
            return FCoref(device="cpu")
        return _cached("fcoref", build)

    def score(self, text, ctx):
        model = self._model()
        pred = model.predict(texts=[text or ""])[0]
        clusters = pred.get_clusters()  # list of lists of surface strings
        findings = []
        for cl in clusters:
            # repeated identical multi-word noun phrase for one entity
            norm = [re.sub(r"\s+", " ", m.strip().lower()) for m in cl]
            for phrase in set(norm):
                if len(phrase.split()) >= 2 and norm.count(phrase) >= self.REPEAT_MIN:
                    n = norm.count(phrase)
                    findings.append({
                        "key": "repeated_np:%s" % phrase, "direction": "too_high", "z": float(n),
                        "value": n, "human": "< %d" % self.REPEAT_MIN,
                        "instruction": ("The entity \"%s\" is named by the same full phrase %d times. A human "
                                        "writer would use a pronoun or a shorter reference for at least some of "
                                        "them. Vary the reference while keeping the referent unambiguous." % (phrase, n)),
                    })
        # pronouns not resolved into any cluster
        clustered = set()
        for cl in clusters:
            for m in cl:
                clustered.add(re.sub(r"\s+", " ", m.strip().lower()))
        toks = [w.lower() for w in _WORD.findall(text or "")]
        for p in _ANAPHORA:
            if p in toks and p not in clustered and not any(p in c.split() for c in clustered):
                findings.append({
                    "key": "unresolved_pronoun:%s" % p, "direction": "ambiguous", "z": 1.2,
                    "value": 1, "human": "resolved",
                    "instruction": ("The pronoun \"%s\" has no clear antecedent resolved in this paragraph. Name "
                                    "the referent so a cold reader can follow it." % p),
                })
        return {"distance": float(len(findings)), "findings": findings}


# ============================ RST discourse structure ============================
@register
class RSTArtifact(Artifact):
    name = "rst_discourse"
    family = "RST discourse parsing"
    library = "isanlp_rst 3.2.2, tchewik/isanlp_rst_v3 (rstdt)"
    description = ("flags flat additive discourse structure (long runs of one coordinating relation) and "
                   "over-signalled relations typical of machine text")
    BUILD_FREE = True
    fire_z = 1.0
    FLAT_RELATIONS = {"joint", "list", "same-unit", "elaboration", "sequence"}
    FLAT_MIN = 3
    THRESH = {"elaboration": 6, "same-unit": 4}   # elaboration is the parser's default-heavy relation

    def _parser(self):
        def build():
            _ensure_hf_home()
            from isanlp_rst.parser import Parser
            return Parser(hf_model_name="tchewik/isanlp_rst_v3", hf_model_version="rstdt", cuda_device=-1)
        return _cached("rst_parser", build)

    @staticmethod
    def _relations(tree):
        acc = []

        def walk(n):
            if n is None:
                return
            if getattr(n, "relation", "elementary") != "elementary":
                acc.append((str(getattr(n, "relation", "")).lower(), getattr(n, "nuclearity", "")))
            walk(getattr(n, "left", None))
            walk(getattr(n, "right", None))

        walk(tree)
        return acc

    def score(self, text, ctx):
        parser = self._parser()
        res = parser(text or "")
        trees = res.get("rst") or []
        if not trees:
            return {"distance": 0.0, "findings": []}
        rels = self._relations(trees[0])
        findings = []
        from collections import Counter
        counts = Counter(r for r, _ in rels)
        for rel in self.FLAT_RELATIONS:
            thr = self.THRESH.get(rel, self.FLAT_MIN)
            if counts.get(rel, 0) >= thr:
                n = counts[rel]
                findings.append({
                    "key": "flat_structure:%s" % rel, "direction": "too_high", "z": float(n),
                    "value": n, "human": "< %d" % thr,
                    "instruction": ("The paragraph's discourse tree joins %d spans with the coordinating "
                                    "relation '%s', a flat additive structure typical of machine text. Combine "
                                    "or subordinate some of these spans to vary the structure, keeping every "
                                    "proposition." % (n, rel)),
                })
        return {"distance": float(len(findings)), "findings": findings}


# ============================ scientific sentence roles ============================
@register
class SentenceRoleArtifact(Artifact):
    name = "sentence_roles"
    family = "scientific sentence-role classification"
    library = "pritamdeka/BioBert-PubMed200kRCT (biomedical-trained review signal)"
    description = ("flags sentence-role drift: a strong conclusion/objective claim sitting in a background "
                   "or method paragraph, and long runs of background padding")
    BUILD_FREE = True
    fire_z = 1.0
    CONF = 0.85
    PAD_MIN = 3
    # section roles where a strong CONCLUSIONS/OBJECTIVE sentence is a possible over-claim
    NON_CLAIM_SECTIONS = {"background", "approach", "method", "result"}

    def _clf(self):
        def build():
            _ensure_hf_home()
            from transformers import pipeline
            return pipeline("text-classification",
                            model="pritamdeka/BioBert-PubMed200kRCT",
                            revision="2c8a24837587d2f440ed6f2c0f4907f9a8faeda6", device=-1)
        return _cached("roles_clf", build)

    def score(self, text, ctx):
        clf = self._clf()
        sents = sentences(text or "")
        if not sents:
            return {"distance": 0.0, "findings": []}
        labels = []
        for s in sents:
            r = clf(s, truncation=True)[0]
            labels.append((s, r["label"].upper(), float(r["score"])))
        findings = []
        role = (ctx or {}).get("rhetorical_role") or (ctx or {}).get("section") or ""
        role = str(role).lower()
        # over-claim drift
        if any(role.startswith(x) or x in role for x in self.NON_CLAIM_SECTIONS):
            for i, (s, lab, sc) in enumerate(labels):
                if lab in ("CONCLUSIONS", "OBJECTIVE") and sc >= self.CONF:
                    findings.append({
                        "key": "role_overclaim:s%d" % i, "direction": "over_claim", "z": 1.0 + sc,
                        "value": sc, "human": "claim matches section",
                        "instruction": ("This sentence reads as a %s (confidence %.2f) inside a %s paragraph: "
                                        "\"%s\". Check that its claim strength matches the evidence and the "
                                        "section; temper it if over-stated, preserving the factual content."
                                        % (lab.lower(), sc, role or "non-conclusion", s[:160])),
                    })
        # background padding run
        run = 0
        for i, (s, lab, sc) in enumerate(labels):
            if lab == "BACKGROUND":
                run += 1
            else:
                run = 0
            if run == self.PAD_MIN:
                findings.append({
                    "key": "background_padding:s%d" % i, "direction": "too_high", "z": 1.0,
                    "value": run, "human": "compressed",
                    "instruction": ("%d consecutive background sentences here read as padding. Compress them "
                                    "while keeping every cited fact and reference." % run),
                })
        return {"distance": float(len(findings)), "findings": findings}


# ============================ argument support/attack ============================
@register
class ArgumentArtifact(Artifact):
    name = "argument_relations"
    family = "argument support/attack relations"
    library = "raruidol/ArgumentMining-EN-ARI-AIF-RoBERTa_L"
    description = ("flags strong standalone claims in a paragraph that no other sentence supports, a sign of "
                   "machine over-assertion")
    BUILD_FREE = True
    fire_z = 1.0
    SUPPORT_LABEL = "Inference"
    CLAIM_CUES = re.compile(r"\b(we (show|demonstrate|prove|find)|our (results?|method|approach)|"
                            r"significantly|outperform|state[- ]of[- ]the[- ]art|clearly|crucial|"
                            r"substantial(ly)?|the key|essential)\b", re.I)
    SUPPORT_MIN = 0.5

    def _model(self):
        def build():
            _ensure_hf_home()
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            tok = AutoTokenizer.from_pretrained("raruidol/ArgumentMining-EN-ARI-AIF-RoBERTa_L",
                                                revision="7e7747dcc124d85e704edb11355fae452edada9c")
            m = AutoModelForSequenceClassification.from_pretrained(
                "raruidol/ArgumentMining-EN-ARI-AIF-RoBERTa_L",
                revision="7e7747dcc124d85e704edb11355fae452edada9c").eval()
            return tok, m, torch
        return _cached("argmine", build)

    def score(self, text, ctx):
        tok, m, torch = self._model()
        sents = sentences(text or "")
        if len(sents) < 2:
            return {"distance": 0.0, "findings": []}
        id2label = m.config.id2label

        def rel(a, b):
            with torch.no_grad():
                p = m(**tok(a, b, return_tensors="pt", truncation=True, max_length=256)).logits.softmax(-1)[0]
            return {id2label[i]: float(v) for i, v in enumerate(p)}

        findings = []
        for i, s in enumerate(sents):
            if not self.CLAIM_CUES.search(s):
                continue
            supported = False
            for j, o in enumerate(sents):
                if i == j:
                    continue
                scores = rel(s, o)
                if scores.get(self.SUPPORT_LABEL, 0.0) >= self.SUPPORT_MIN:
                    supported = True
                    break
            if not supported:
                findings.append({
                    "key": "unsupported_claim:s%d" % i, "direction": "over_assert", "z": 1.1,
                    "value": 0, "human": "grounded",
                    "instruction": ("The strong claim \"%s\" is not supported by any other sentence in this "
                                    "paragraph (the argument model finds no supporting relation). If the paper "
                                    "supports it elsewhere, ground it or add the support; otherwise soften the "
                                    "standalone assertion. Do not invent evidence." % s[:160]),
                })
        return {"distance": float(len(findings)), "findings": findings}


# ============================ implicit PDTB relations + connective sense ============================
@register
class DiscourseRelationArtifact(Artifact):
    name = "discourse_relations"
    family = "implicit PDTB relations + connective-sense disambiguation"
    library = ("murathankurfali/bert-large-uncased-pdtb2-explicit-four-way (connective sense) + "
               "sileod/roberta-base-discourse-marker-prediction (implicit relations)")
    description = ("classifies the discourse relation between adjacent sentences, using the explicit "
                   "connective's sense when one is present and predicting the implicit relation marker "
                   "otherwise; flags over-signalled transitions and flat additive relation runs")
    BUILD_FREE = True
    fire_z = 1.0
    OVERSIGNAL_MIN = 3   # this many sentence-initial explicit connectives -> over-signalling
    RUN_MIN = 3          # this many consecutive same-sense relations -> flat additive run

    def _models(self):
        def build():
            _ensure_hf_home()
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            ct = AutoTokenizer.from_pretrained("murathankurfali/bert-large-uncased-pdtb2-explicit-four-way")
            cm = AutoModelForSequenceClassification.from_pretrained(
                "murathankurfali/bert-large-uncased-pdtb2-explicit-four-way").eval()
            it = AutoTokenizer.from_pretrained("sileod/roberta-base-discourse-marker-prediction")
            im = AutoModelForSequenceClassification.from_pretrained(
                "sileod/roberta-base-discourse-marker-prediction").eval()
            return torch, ct, cm, it, im
        return _cached("discourse_rel", build)

    def score(self, text, ctx):
        torch, ct, cm, it, im = self._models()
        sents = sentences(text or "")
        if len(sents) < 2:
            return {"distance": 0.0, "findings": []}
        rels = []  # (sentence_index, explicit_bool, connective_or_marker, sense_or_None)
        for i in range(1, len(sents)):
            a, b = sents[i - 1], sents[i]
            mconn = _EXPLICIT_CONN.match(b)
            if mconn:
                with torch.no_grad():
                    p = cm(**ct(a, b, return_tensors="pt", truncation=True, max_length=128)).logits.softmax(-1)[0]
                rels.append((i, True, mconn.group(1).lower(), cm.config.id2label[int(p.argmax())]))
            else:
                with torch.no_grad():
                    p = im(**it(a, b, return_tensors="pt", truncation=True, max_length=128)).logits.softmax(-1)[0]
                mk = im.config.id2label[int(p.argmax())]
                rels.append((i, False, mk.strip().strip(","), _sense_of_marker(mk)))
        findings = []
        openers = []
        for s in sents:
            mo = _SCAFFOLD_OPENER.match(s)
            if mo:
                openers.append(mo.group(1).lower())
        if len(openers) >= self.OVERSIGNAL_MIN:
            findings.append({
                "key": "oversignalled_openers", "direction": "too_high", "z": float(len(openers)),
                "value": len(openers), "human": "fewer scaffolded openers",
                "instruction": ("%d of %d sentences open with a discourse scaffolding marker (%s). Machine text "
                                "over-signals structure with connectives, enumerators and stance openers. Where the "
                                "relation is clear from the content, drop or fold some openers, preserving the logic "
                                "and every proposition." % (len(openers), len(sents), ", ".join(sorted(set(openers))))),
            })
        run = 1
        for j in range(1, len(rels)):
            if rels[j][3] is not None and rels[j][3] == rels[j - 1][3]:
                run += 1
            else:
                run = 1
            if run == self.RUN_MIN and rels[j][3] is not None:
                findings.append({
                    "key": "flat_relation_run:%s:s%d" % (rels[j][3], rels[j][0]), "direction": "too_high",
                    "z": float(run), "value": run, "human": "< %d" % self.RUN_MIN,
                    "instruction": ("%d consecutive sentences carry the same %s discourse relation, an additive "
                                    "pattern typical of machine text. Combine or subordinate some, or vary the "
                                    "relation, keeping every proposition." % (run, rels[j][3])),
                })
        return {"distance": float(len(findings)), "findings": findings}
