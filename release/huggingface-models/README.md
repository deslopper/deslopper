---
license: apache-2.0
library_name: transformers
tags:
  - text-classification
  - academic-writing
  - deslopper
---

# Deslopper local models

This repository contains seven optional Deslopper model families: Scalar, CORAL, MLL, Expanded, Ranker, Soft CRF, and Staged. They estimate Pangram-like passage or span outputs locally. They do not select revisions and do not establish authorship.

## Public evaluation

We evaluated the models on two public academic ML datasets using Pangram 4.1:

* Pre-2023 ML papers: 24 paragraphs, all labeled Human.
* Reviewer-flagged ICLR 2027 submissions: 24 paragraphs, with 22 AI, 1 Mixed, and 1 Human.

| Model | AI-fraction mean absolute error | Three-label agreement |
|---|---:|---:|
| Soft CRF | 0.067 | 89.6% |
| Staged | 0.155 | 45.8% |
| Scalar | 0.041 | n/a |
| MLL | 0.035 | 95.8% |
| Expanded | 0.043 | n/a |
| CORAL | 0.032 | 93.8% |

The Ranker compares revisions of the same source and therefore is not evaluated on this single-passage dataset.

The base checkpoint is [Microsoft DeBERTa-v3-base](https://huggingface.co/microsoft/deberta-v3-base) and retains its [MIT license](https://github.com/microsoft/DeBERTa/blob/master/LICENSE).

## Usage

Install Deslopper with the optional detector dependencies, download the pinned model files, and run:

```text
deslopper detect input.jsonl output.jsonl
```

Each input line contains a `text` field and optional `id`. Outputs contain exact input hashes and model-specific predictions.

## Authors

Siva Rajesh Kasa, Santhosh Kasa, and Owais Makroo.

## Citation

[Cite Deslopper in BibTeX](../../CITATION.bib).
