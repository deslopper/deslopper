"""The six-category slop index used by the Deslopper paper.

The feature definitions, directions, correlation groups and academic ML reference
coefficients are frozen. A user calibration keeps the definitions, directions and
groups, and refits only the length-adjusted means and residual scales from the
user's reference paragraphs.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_COEFFICIENTS = HERE / "data" / "slop_index_coefficients.json"
REPAIRS = {
    "colon_before_clause_per100": "colon_role_clause_relation_per100",
    "colon_before_list_per100": "colon_role_list_intro_per100",
    "wh_cleft_per_sentence": "wh_initial_true_wh_cleft_per_sentence",
}


def load_coefficients(path: Path | str = DEFAULT_COEFFICIENTS) -> dict:
    target = Path(path)
    data = json.loads(target.read_text(encoding="utf-8"))
    required = {"columns", "signs", "clusters"}
    if not required <= set(data):
        raise ValueError("slop-index coefficients lack required fields")
    if len(data["columns"]) != len(data["signs"]):
        raise ValueError("slop-index column and direction counts differ")
    data["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
    return data


def _tree_features(root) -> dict:
    counts = Counter()
    leaves = max_depth = total_depth = 0
    stack = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        if node is None:
            continue
        if getattr(node, "relation", "elementary") == "elementary":
            leaves += 1
            total_depth += depth
            max_depth = max(max_depth, depth)
            continue
        counts[str(node.relation).lower()] += 1
        stack.extend(((getattr(node, "left", None), depth + 1),
                      (getattr(node, "right", None), depth + 1)))
    if not leaves:
        raise ValueError("RST parser returned no discourse units")
    return {"leaves": leaves, "depth": max_depth,
            "mean_leaf_depth": total_depth / leaves,
            "relations": dict(counts), "ok": True}


def _rst_values(row: dict, words: int, labels: list[str]) -> dict:
    nodes = sum(row["relations"].values())
    if not row.get("ok") or nodes != row["leaves"] - 1:
        raise ValueError("RST tree is incomplete")
    values = {
        "rst_units_per100": 100 * row["leaves"] / max(1, words),
        "rst_normalized_depth": row["mean_leaf_depth"] / max(1, math.log2(row["leaves"])),
    }
    values.update({"rst_share_" + label:
                   (row["relations"].get(label, 0) / nodes if nodes else None)
                   for label in labels})
    return values


def extract_features(text: str, coefficients: dict | None = None,
                     analyzer=None, rst_parser=None) -> dict:
    """Measure one complete paragraph with the same backends as the frozen score."""
    if not text.strip():
        raise ValueError("cannot score empty text")
    coefficients = coefficients or load_coefficients()
    if analyzer is None:
        from deslopper.native_rewrite import SuiteAnalyzer
        analyzer = SuiteAnalyzer(want_benepar=False, use_gpu=False)
    measured = analyzer.profile(text)
    error = measured.get("_error")
    if error:
        raise RuntimeError("linguistic feature extraction failed: " + str(error))
    words = len(text.split())
    labels = [name[len("rst_share_"):] for name, area in coefficients["columns"]
              if area == "Discourse trees" and name.startswith("rst_share_")]
    if rst_parser is None:
        from deslopper.artifacts.plugins.discourse_models import RSTArtifact
        rst_parser = RSTArtifact()._parser()
    parsed = rst_parser(text)
    trees = parsed.get("rst") or []
    if not trees:
        raise RuntimeError("RST parser returned no tree")
    rst = _rst_values(_tree_features(trees[0]), words, labels)
    vector = []
    missing = []
    for name, area in coefficients["columns"]:
        key = REPAIRS.get(name, name)
        value = rst.get(name) if area == "Discourse trees" else measured.get(key)
        if value is None:
            vector.append(float("nan"))
            missing.append(name)
        else:
            vector.append(float(value))
    return {"features": vector, "words": words, "missing": missing,
            "parser_status": analyzer.engine.status()}


def _score_one(vector: np.ndarray, words: int, params: list,
               signs: np.ndarray, clusters: dict) -> tuple[dict, float]:
    z = np.zeros(len(vector), dtype=float)
    log_words = math.log(max(1, words))
    for j, row in enumerate(params):
        if row is None or not np.isfinite(vector[j]):
            continue
        intercept, slope, center, scale = row
        z[j] = signs[j] * np.clip(
            (vector[j] - intercept - slope * (log_words - center)) / scale, -3, 3)
    categories = {}
    for category, groups in clusters.items():
        categories[category] = float(np.mean([np.mean(z[group]) for group in groups]))
    return categories, float(np.mean(list(categories.values())))


def score_features(vector, words: int, coefficients: dict,
                   custom: dict | None = None, mode: str = "academic_ml") -> dict:
    """Score a measured vector against academic ML, a user corpus, or both."""
    values = np.asarray(vector, dtype=float)
    signs = np.asarray(coefficients["signs"], dtype=float)
    clusters = coefficients["clusters"]
    if values.shape != signs.shape:
        raise ValueError("feature vector does not match frozen column definitions")
    scores = {}
    if mode in {"academic_ml", "combined"}:
        refs = coefficients.get("by_arxiv_field")
        if not refs:
            raise ValueError("academic ML coefficients are missing")
        rows = [_score_one(values, words, refs[field], signs, clusters)
                for field in sorted(refs)]
        scores["academic_ml"] = {
            "categories": {name: float(np.mean([row[0][name] for row in rows]))
                           for name in clusters},
            "slop_index": float(np.mean([row[1] for row in rows])),
        }
    if mode in {"user", "combined"}:
        if not custom or custom.get("columns") != coefficients["columns"]:
            raise ValueError("a matching user calibration is required")
        custom_clusters = custom.get("clusters", clusters)
        categories, index = _score_one(values, words, custom["reference_params"], signs, custom_clusters)
        scores["user"] = {"categories": categories, "slop_index": index}
    if mode not in {"academic_ml", "user", "combined"}:
        raise ValueError("reference mode must be academic_ml, user, or combined")
    chosen = (scores["academic_ml"] if mode == "academic_ml" else
              scores["user"] if mode == "user" else
              {"categories": {name: float(np.mean([scores[k]["categories"][name]
                                                    for k in ("academic_ml", "user")]))
                              for name in clusters},
               "slop_index": float(np.mean([scores[k]["slop_index"]
                                              for k in ("academic_ml", "user")]))})
    return {"reference_mode": mode, "slop_index": chosen["slop_index"],
            "categories": chosen["categories"], "references": scores,
            "coefficients_sha256": coefficients.get("sha256")}


def score_text(text: str, coefficients_path: Path | str = DEFAULT_COEFFICIENTS,
               custom_path: Path | str | None = None, mode: str = "academic_ml",
               analyzer=None, rst_parser=None) -> dict:
    coefficients = load_coefficients(coefficients_path)
    measured = extract_features(text, coefficients, analyzer, rst_parser)
    custom = json.loads(Path(custom_path).read_text(encoding="utf-8")) if custom_path else None
    result = score_features(measured["features"], measured["words"], coefficients, custom, mode)
    result.update(words=measured["words"], missing_features=measured["missing"],
                  feature_values=dict((name, (None if not np.isfinite(measured["features"][i])
                                              else measured["features"][i]))
                                      for i, (name, _area) in enumerate(coefficients["columns"])))
    return result


def fit_reference(vectors, words, coefficients: dict, source: str) -> dict:
    """Fit length-adjusted means and scales while retaining frozen directions and groups."""
    x = np.asarray(vectors, dtype=float)
    n = np.asarray(words, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(coefficients["columns"]):
        raise ValueError("reference measurements do not match frozen columns")
    if len(x) < 20:
        raise ValueError("custom calibration requires at least 20 paragraphs")
    log_words = np.log(np.maximum(1, n))
    center = float(log_words.mean())
    params = []
    unavailable = []
    for j, (name, _area) in enumerate(coefficients["columns"]):
        finite = np.isfinite(x[:, j])
        if finite.mean() < 0.8 or finite.sum() < 2:
            params.append(None); unavailable.append({"feature": name, "reason": "less than 80% coverage"}); continue
        xx = log_words[finite] - center
        yy = x[finite, j]
        slope, intercept = np.linalg.lstsq(np.column_stack([xx, np.ones(len(xx))]), yy, rcond=None)[0]
        residual = yy - (intercept + slope * xx)
        scale = float(np.std(residual, ddof=1))
        if not np.isfinite(scale) or scale < 1e-8:
            params.append(None); unavailable.append({"feature": name, "reason": "no usable variation"}); continue
        params.append([float(intercept), float(slope), center, scale])
    available = {i for i, row in enumerate(params) if row is not None}
    custom_clusters = {category: [[i for i in group if i in available]
                                  for group in groups]
                       for category, groups in coefficients["clusters"].items()}
    custom_clusters = {category: [group for group in groups if group]
                       for category, groups in custom_clusters.items()}
    empty = [category for category, groups in custom_clusters.items() if not groups]
    if empty:
        raise ValueError("custom corpus cannot calibrate categories: " + ", ".join(empty))
    return {
        "schema_version": 1,
        "source": source,
        "paragraphs": int(len(x)),
        "columns": coefficients["columns"],
        "signs": coefficients["signs"],
        "clusters": custom_clusters,
        "reference_params": params,
        "unavailable": unavailable,
        "frozen_coefficients_sha256": coefficients.get("sha256"),
    }


def paragraphs_from_directory(directory: Path) -> list[tuple[str, str]]:
    from .documents import iter_documents, paragraphs
    rows = []
    for path, document_text in iter_documents(directory):
        for index, text in enumerate(paragraphs(document_text)):
            rows.append((f"{path.relative_to(directory).as_posix()}:{index}", text))
    return rows
