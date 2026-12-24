"""Meaning-model backends for the shared preservation contract.

The contract (preservation_contract.check) accepts a dict of backends: name -> callable(source,
candidate) returning a float, or None when the value is unavailable. A None callable, a None
return value, an ImportError or any other exception is reported as null with status
"unavailable" or "error: ...", and never decides the result.

Two ways to supply the values:

* precomputed_backends(scores, item_id): look up values computed on a GPU host by
  backend/score_meaning_gpu.py (bidirectional NLI with cross-encoder/nli-deberta-v3-base and
  all-mpnet-base-v2 cosine). A missing item gives null values.
* live_backends(): load the same models in-process when torch, transformers and
  sentence-transformers are importable and the models are cached; otherwise every backend is
  null with status "unavailable". Nothing is downloaded (local_files_only).

Known boundary: sentence- and paragraph-level NLI does not reliably see logical operators
(negation scope, quantifiers, entailed -> entangled). The exact checks stay mandatory beside it
(NLI scored entailed -> entangled corruptions above 0.99).
"""
import json

BACKEND_NAMES = ("entailment", "embedding_cosine")


def load_scores(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["item_id"]] = r
    return out


def precomputed_backends(scores, item_id):
    row = scores.get(item_id) if scores is not None else None
    if row is None:
        return {n: None for n in BACKEND_NAMES}
    return {n: (lambda s, c, v=row.get(n): v) for n in BACKEND_NAMES}


def live_backends(device=None):
    try:
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError:
        return {n: None for n in BACKEND_NAMES}
    try:
        dev = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        name = "cross-encoder/nli-deberta-v3-base"
        tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(name, local_files_only=True).to(dev).eval()
        ei = [int(i) for i, l in model.config.id2label.items() if l.lower() == "entailment"][0]
        emb = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=dev, local_files_only=True)
    except Exception:  # noqa: BLE001 - models not cached: report unavailable, never 0
        return {n: None for n in BACKEND_NAMES}

    def ent(s, c):
        t = tok([s, c], [c, s], padding=True, truncation=True, max_length=512, return_tensors="pt").to(dev)
        with torch.no_grad():
            p = torch.softmax(model(**t).logits.float(), -1)[:, ei].cpu().tolist()
        return min(p)

    def cos(s, c):
        e = emb.encode([s, c], convert_to_tensor=True, normalize_embeddings=True)
        return float((e[0] * e[1]).sum())

    return {"entailment": ent, "embedding_cosine": cos}
