"""Academic discourse and document-structure artifact."""
import math

import numpy as np

from .. import Artifact, register
from ... import academic_discourse as ad

MEASUREMENT_ONLY = {
    "paragraphs_per_100_sentences",
    "single_sentence_paragraph_share",
    "paragraph_word_cv",
    "paragraph_sentence_count_cv",
    "sentence_length_cv",
    "cars_contribution_before_gap",
    "repeated_sentence_template_share",
    "formulaic_frame_per100_sentences",
}


@register
class AcademicDiscourse(Artifact):
    name = "academic_discourse"
    library = "text linguistics, CARS move order, lexical cohesion, paragraph unity, and coarse token-class templates"
    description = "paragraph unity and transitions, repeated sentence templates, rhetorical scaffolds, definition timing, terminology consistency, and introduction move order"
    NEEDS = {"human", "contrast"}
    fire_z = 0.75

    def build(self, docs, outdir, nlp=None, unit_words=180, units_per_doc=2, **kw):
        by_side = {"human": [], "contrast": []}
        doc_counts = {"human": 0, "contrast": 0}
        for doc in docs:
            side = doc.get("side")
            if side not in by_side:
                continue
            doc_counts[side] += 1
            pars = ad.paragraphs(doc["text"])
            units, current, count = [], [], 0
            for paragraph in pars:
                words = len(paragraph.split())
                if current and count + words > unit_words:
                    units.append("\n\n".join(current)); current, count = [], 0
                current.append(paragraph); count += words
            if current:
                units.append("\n\n".join(current))
            units = [u for u in units if len(u.split()) >= max(40, unit_words // 3)]
            if len(units) > units_per_doc:
                units = [units[int(i * (len(units) - 1) / max(1, units_per_doc - 1))]
                         for i in range(units_per_doc)]
            for unit in units:
                result = ad.analyse(unit, nlp=None, section=doc.get("section", "introduction"))
                by_side[side].append(result["metrics"])
        stats = {}
        keys = sorted({k for row in by_side["human"] for k, v in row.items() if isinstance(v, (int, float)) and v is not None})
        for key in keys:
            h = [row[key] for row in by_side["human"] if isinstance(row.get(key), (int, float)) and math.isfinite(row[key])]
            c = [row[key] for row in by_side["contrast"] if isinstance(row.get(key), (int, float)) and math.isfinite(row[key])]
            if len(h) < 5:
                continue
            mean = float(np.mean(h))
            sd = float(np.std(h, ddof=1)) if len(h) > 1 else 0.0
            effect = float((np.mean(c) - mean) / sd) if c and sd else 0.0
            stats[key] = {"mean": mean, "sd": sd, "effect": effect, "n_human": len(h), "n_contrast": len(c)}
        return self.write(outdir, {"stats": stats},
                          {"human_docs": doc_counts["human"], "contrast_docs": doc_counts["contrast"],
                           "human_units": len(by_side["human"]), "contrast_units": len(by_side["contrast"]),
                           "unit_words": unit_words, "units_per_doc": units_per_doc,
                           "measurements": len(stats)})

    def _result(self, text, ctx):
        cache = ctx.setdefault("_academic_discourse", {})
        key = (text, ctx.get("section", "unknown"))
        if key not in cache:
            cache[key] = ad.analyse(text, nlp=None, section=key[1])
        return cache[key]

    def score(self, text, ctx):
        result = self._result(text, ctx)
        findings = []
        distances = []
        for key, st in self.data.get("stats", {}).items():
            value = result["metrics"].get(key)
            if value is None or not st.get("sd") or abs(st.get("effect", 0.0)) < 0.2:
                continue
            z = (value - st["mean"]) / st["sd"]
            toward_contrast = z * (1 if st["effect"] > 0 else -1)
            distances.append(max(0.0, toward_contrast))
            if toward_contrast >= self.fire_z:
                findings.append({"key": key, "z": toward_contrast, "raw_z": z, "value": value,
                                 "human": st["mean"], "direction": "too_high" if st["effect"] > 0 else "too_low"})
        for frame in result["frames"]:
            metric = "frame_%s_per100_sentences" % frame["kind"]
            if self.data.get("stats", {}).get(metric, {}).get("effect", 0.0) >= 0.2:
                findings.append({"key": "formulaic_frame:%s:%d" % (frame["kind"], frame["start"]), "z": 1.5,
                                 "direction": "too_high", "span": frame["span"], "kind": frame["kind"]})
        template_effect = self.data.get("stats", {}).get("repeated_sentence_template_share", {}).get("effect", 0.0)
        if template_effect >= 0.2:
            for pair in result["template_pairs"]:
                findings.append({"key": "repeated_template:%d" % pair["first"], "z": 1.5, "direction": "too_high",
                                 "sentences": pair["sentences"], "template": pair["template"]})
        for term in result["terms_before_definition"]:
            findings.append({"key": "term_before_definition:%s" % term["term"], "z": 2.0, "direction": "too_high", **term})
        for term in result["inconsistent_definitions"]:
            findings.append({"key": "inconsistent_definition:%s" % term["term"], "z": 2.0, "direction": "too_high", **term})
        if result["cars"]["order_problem"]:
            findings.append({"key": "cars_contribution_before_gap", "z": 1.0, "direction": "too_high",
                             "contribution_sentence": result["cars"]["contribution_sentence"],
                             "gap_sentence": result["cars"]["gap_sentence"]})
        return {"distance": float(np.mean(distances)) if distances else 0.0, "findings": findings,
                "details": {k: result[k] for k in ("abrupt_transitions", "template_pairs", "frames", "cars",
                                                    "terms_before_definition", "inconsistent_definitions")}}

    def target_for(self, finding, text, ctx):
        key = finding["key"]
        if key in MEASUREMENT_ONLY or key == "cars_contribution_before_gap":
            return None
        if key.startswith("formulaic_frame:"):
            instruction = ('rhetorical frame "%s": remove the stock frame and keep the concrete claim or contribution; '
                           'do not add a summary sentence or change the claim order') % finding.get("span", "")
        elif key.startswith("repeated_template:"):
            a, b = finding["sentences"]
            instruction = ('adjacent sentences repeat one grammatical template: "%s" / "%s". Rebuild one sentence '
                           'with a different subject or information order while keeping every proposition and technical term') % (a[:180], b[:180])
        elif key.startswith("term_before_definition:"):
            instruction = ('term "%s" appears before its existing definition "%s". Move the existing definition to the '
                           'first use; add no information and keep the same term everywhere') % (finding["term"], finding["expansion"])
        elif key.startswith("inconsistent_definition:"):
            instruction = ('term "%s" has more than one expansion (%s). Use the paper-defined expansion consistently; '
                           'do not merge concepts') % (finding["term"], "; ".join(finding["expansions"]))
        elif key in {"abrupt_paragraph_transition_share", "adjacent_paragraph_overlap_mean"}:
            instruction = ('adjacent paragraphs carry too little terminology forward. Rewrite the opening sentence so its '
                           'subject names the entity continued from the previous paragraph; do not invent a relation or add a stock connective')
        elif key == "paragraph_unity_mean":
            instruction = ('one or more paragraphs mix sentences with little shared subject matter. Rebuild the paragraph '
                           'around its existing controlling claim, keeping every sentence-level proposition and the paragraph order')
        elif key == "repeated_sentence_template_share":
            instruction = ('too many adjacent sentences repeat one grammatical template. Change subjects and information '
                           'order across the run while preserving every claim and technical term')
        elif key == "formulaic_frame_per100_sentences":
            instruction = ('the section overuses contribution, enumeration, wrap-up, binary, or section-announcement frames. '
                           'State their concrete content directly and preserve the order and force of every claim')
        else:
            return None
        return {"artifact": self.name, "key": key, "direction": finding["direction"],
                "priority": min(abs(finding["z"]), 5.0), "text": instruction,
                "before": finding.get("span"), "after": []}
