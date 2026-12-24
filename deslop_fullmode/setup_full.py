"""Prepare full-mode model caches and derived human n-gram evidence."""
from collections import Counter
import json
import os
from pathlib import Path
import tempfile

from deslopper import artifacts

MODEL_IDS = [
    ("sequence", "pritamdeka/BioBert-PubMed200kRCT", "2c8a24837587d2f440ed6f2c0f4907f9a8faeda6"),
    ("sequence", "raruidol/ArgumentMining-EN-ARI-AIF-RoBERTa_L", "7e7747dcc124d85e704edb11355fae452edada9c"),
    ("sequence", "murathankurfali/bert-large-uncased-pdtb2-explicit-four-way", None),
    ("sequence", "sileod/roberta-base-discourse-marker-prediction", None),
]


def build_human_ngram_reference(corpus_path, output_path):
    """Write derived counts only. No source paragraph is copied into the artifact."""
    unigram, bigram, trigram = Counter(), Counter(), Counter()
    documents = 0
    for row in artifacts.read_corpus(corpus_path):
        if row.get("side") != "human" or str(row.get("era")) not in ("2018", "2022"):
            continue
        tokens = artifacts.words(row["text"])
        unigram.update(tokens)
        bigram.update(" ".join(group) for group in zip(tokens, tokens[1:]))
        trigram.update(" ".join(group) for group in zip(tokens, tokens[1:], tokens[2:]))
        documents += 1
    if documents < 3:
        raise ValueError("reference corpus needs at least three pre-2023 human documents")
    result = {
        "schema": 1, "documents": documents,
        "unigram_total": sum(unigram.values()),
        "bigram_total": sum(bigram.values()),
        "trigram_total": sum(trigram.values()),
        "unigram": dict(unigram), "bigram": dict(bigram), "trigram": dict(trigram),
    }
    target = Path(output_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=str(target.parent),
                                     prefix=target.name + ".", delete=False) as handle:
        json.dump(result, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")
        temporary = handle.name
    os.replace(temporary, target)
    return {"path": str(target), "documents": documents,
            "unigrams": len(unigram), "bigrams": len(bigram),
            "trigrams": len(trigram)}


def dependency_and_model_manifest(cache_dir):
    import hashlib
    import importlib.metadata
    from huggingface_hub import hf_hub_download, model_info
    package_names = [
        "numpy", "spacy", "spacy-transformers", "stanza", "benepar", "fastcoref",
        "scikit-learn", "transformers", "torch", "isanlp-rst",
    ]
    packages = {}
    for name in package_names:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    specs = [(model_id, revision) for _kind, model_id, revision in MODEL_IDS]
    specs += [("biu-nlp/f-coref", None), ("tchewik/isanlp_rst_v3", "rstdt")]
    models = []
    for model_id, revision in specs:
        item = {"model_id": model_id, "requested_revision": revision,
                "resolved_revision": None, "license": None,
                "config_sha256": None, "status": "ok"}
        try:
            info = model_info(model_id, revision=revision)
            item["resolved_revision"] = info.sha
            card = getattr(info, "card_data", None)
            item["license"] = getattr(card, "license", None) if card else None
            config_path = hf_hub_download(model_id, "config.json", revision=revision,
                                          cache_dir=cache_dir)
            item["config_sha256"] = hashlib.sha256(Path(config_path).read_bytes()).hexdigest()
        except Exception as exc:
            item["status"] = "metadata_error: %s: %s" % (type(exc).__name__, exc)
        models.append(item)
    return {"packages": packages, "models": models}


def download_models(cache_dir):
    cache = str(Path(cache_dir).expanduser().resolve())
    os.environ["HF_HOME"] = cache
    os.environ["DESLOP_HF_HOME"] = cache
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    completed = []
    import spacy
    try:
        spacy.load("en_core_web_trf")
    except OSError:
        from spacy.cli import download
        download("en_core_web_trf")
    completed.append("en_core_web_trf")
    try:
        import stanza
        stanza.download("en", model_dir=os.path.join(cache, "stanza"), verbose=False)
        completed.append("stanza:en")
    except Exception as exc:
        raise RuntimeError("stanza model preparation failed: %s" % exc)
    try:
        import benepar
        benepar.download("benepar_en3", download_dir=os.path.join(cache, "benepar"))
        completed.append("benepar_en3")
    except Exception as exc:
        raise RuntimeError("benepar model preparation failed: %s" % exc)
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    for _kind, model_id, revision in MODEL_IDS:
        kwargs = {"cache_dir": cache}
        if revision:
            kwargs["revision"] = revision
        AutoTokenizer.from_pretrained(model_id, **kwargs)
        AutoModelForSequenceClassification.from_pretrained(model_id, **kwargs)
        completed.append(model_id)
    from fastcoref import FCoref
    FCoref(device="cpu")
    completed.append("biu-nlp/f-coref")
    from isanlp_rst.parser import Parser
    Parser(hf_model_name="tchewik/isanlp_rst_v3", hf_model_version="rstdt",
           cuda_device=-1)
    completed.append("tchewik/isanlp_rst_v3:rstdt")
    return {"cache_dir": cache, "models": completed}


def _write_manifest(cache, value):
    target = Path(cache) / "deslopper_setup_manifest.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, target)
    return str(target)


def run_setup(reference_corpus, cache_dir, ngram_output=None, download=False):
    cache = Path(cache_dir).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    ngram_output = ngram_output or str(cache / "human_ngram_reference.json")
    result = {
        "human_ngram": build_human_ngram_reference(reference_corpus, ngram_output),
        "models": None,
        "manifest": None,
        "environment": {
            "DESLOP_REFERENCE_CORPUS": str(Path(reference_corpus).expanduser().resolve()),
            "DESLOP_NGRAM_REF": str(Path(ngram_output).expanduser().resolve()),
            "DESLOP_HF_HOME": str(cache),
        },
    }
    if download:
        result["models"] = download_models(cache)
        result["dependency_and_model_manifest"] = dependency_and_model_manifest(str(cache))
    result["manifest"] = _write_manifest(cache, result)
    return result
