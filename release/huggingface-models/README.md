---
language:
  - en
license: other
license_name: deslopper-noncommercial-1.0
license_link: LICENSE
base_model: microsoft/deberta-v3-base
library_name: pytorch
pipeline_tag: text-classification
tags:
  - ai-text-detection
  - academic-writing
  - token-classification
  - deslopper
---

# Deslopper local models

These seven local models estimate how Pangram 4.1 scores English academic ML prose. **CORAL** had the lowest mean absolute error for the AI fraction on 48 public paragraphs. **MLL** agreed most often with Pangram’s passage label. **Soft CRF** returns the text, offsets, and class probabilities for each labeled span. The released scoring command runs on CPU without a Pangram account. Deslopper’s editor and corpus-relative slop index can also be used independently of these detectors.

## Run CORAL on one paragraph

Use Python 3.11 or 3.12. Install the released package, then download CORAL with its shared DeBERTa files (4.1 GB).

```bash
python -m pip install "deslopper[detectors,hub] @ https://github.com/deslopper/deslopper/releases/download/v0.4.0rc2/deslopper-0.4.0rc2-py3-none-any.whl"
```

```python
from huggingface_hub import snapshot_download

snapshot_download(
    "Deslopper/deslopper-models",
    revision="79b85c2a5e987d15a36beaac1d6bcef03fa53c75",
    allow_patterns=["models/base/*", "models/coral/*", "models/manifest.json"],
    local_dir="deslopper-files",
)
```

Save the following line as `sample.jsonl`. For a batch, put each passage on its own line as a JSON object with a `text` field. The optional `id` is copied to the output.

```json
{"id":"example","text":"We split the data by paper. Each paragraph from a given paper appears in the same split."}
```

```bash
deslopper --assets deslopper-files detect --model coral sample.jsonl predictions.jsonl
```

If you already use a Deslopper configuration, enable its `detectors` setting. Choose a new output filename for each run.

For this paragraph, the released model returns `detectors.coral.predicted_fractions` of **[0.9484, 0.0247, 0.0269]** (rounded). The entries estimate Pangram’s Human, AI-assisted, and AI fractions, in that order. Pangram weights each span’s class probabilities by its character length. Here the estimated AI fraction is 2.69%. These scores describe a detector’s response to the writing. They cannot establish who wrote it.

## Choose a model

| CLI name | What it returns | How to use it |
| --- | --- | --- |
| `coral` | `predicted_fractions`, three fractions from an ordinal head | Estimate the Human, AI-assisted, and AI shares of a paragraph. |
| `mll` | `predicted_fractions`, three fractions from a softmax head | Estimate the same three shares and derive a passage label. |
| `soft-crf` | `fraction_human`, `fraction_ai_assisted`, `fraction_ai`, `prediction`, and `windows` | Highlight spans and inspect the three class probabilities for each span. |
| `staged` | `predicted_fractions`, `prediction`, and `spans` | Inspect an alternative span prediction and its passage label. |
| `scalar`, `expanded` | `predicted_fraction_ai`, one number from 0 to 1 | Estimate the AI fraction when you only need one score. |
| `ranker` | `rank_score`, one number from 0 to 1 | Compare revisions of the **same** passage. The lower score identifies the revision the model expects to receive the lower Pangram AI fraction. |

To derive a passage label from three fractions, use **Human** if the Human fraction is at least 0.90, **AI** if the AI fraction is at least 0.80, and **Mixed** otherwise. Soft CRF and Staged return this label directly. Their span offsets are zero-based, with an exclusive end, so `text[start_index:end_index]` recovers the highlighted text. The middle entry in a fraction vector means AI-assisted. Mixed is a label for the whole passage.

## Agreement with Pangram 4.1

We evaluated one paragraph per paper on two public academic ML datasets. Pangram labeled all 24 paragraphs from pre-2023 ML papers Human. Of 24 paragraphs from reviewer-flagged ICLR 2027 submissions, it labeled 22 AI, 1 Mixed, and 1 Human.

**MAE** is the mean absolute difference between the predicted and Pangram AI fractions. An MAE of 0.032 is an average difference of 3.2 percentage points. **MSE** is the mean squared difference on the 0 to 1 fraction scale. The final column counts exact matches to Pangram’s Human, Mixed, or AI passage label.

| Model | Pre-2023 MAE | ICLR 2027 MAE | Overall MAE | Overall MSE | Passage labels agreed |
| --- | ---: | ---: | ---: | ---: | ---: |
| CORAL | 0.006 | 0.059 | 0.032 | 0.0217 | 45/48 |
| MLL | 0.006 | 0.063 | 0.035 | 0.0215 | 46/48 |
| Soft CRF | 0.042 | 0.091 | 0.067 | 0.0298 | 43/48 |
| Staged | 0.253 | 0.057 | 0.155 | 0.0539 | 22/48 |
| Scalar | 0.019 | 0.064 | 0.041 | 0.0215 | Fraction only |
| Expanded | 0.021 | 0.066 | 0.043 | 0.0219 | Fraction only |

MLL labeled all 24 pre-2023 paragraphs Human. CORAL labeled 23 Human and 1 Mixed. Ranker orders revisions of the same passage, so these single-paragraph examples do not test its ordering accuracy.

Across 48,095 characters, Soft CRF agreed with Pangram’s span label on **96.5%** and Staged on **97.4%**. Pangram changed labels inside a paragraph only once. Soft CRF predicted 15 such changes and Staged predicted 0. Neither model located Pangram’s change at the exact character.

Staged marked each pre-2023 paragraph as a single Human span. Its estimated Human fractions ranged from 0.69 to 0.77, below the 0.90 threshold for a Human passage label. It therefore labeled all 24 passages Mixed.

## Architecture and input length

Each checkpoint uses Microsoft DeBERTa-v3-base with 12 Transformer layers and a hidden size of 768. The encoder and output head together have about **184 million parameters per checkpoint**. Inference uses FP32. [Base model](https://huggingface.co/microsoft/deberta-v3-base) · [Inference code](https://github.com/deslopper/deslopper/blob/v0.4.0rc2/ih_editor/detectors.py)

The passage models average the unpadded token representations, then apply an output head. Scalar, Expanded, and Ranker use a scalar sigmoid output. MLL uses a three-way softmax. CORAL uses two ordered thresholds to produce the three fractions. Each family averages its checkpoints’ predictions. These five families read the first **512 tokens**, including special tokens. Their output includes the token count and a `truncated` flag.

Soft CRF and Staged each use one checkpoint. They encode longer texts in 512-token windows with a 64-token overlap, average token scores in the overlap, and use a linear-chain conditional random field (CRF) to assign contiguous span labels. The three passage fractions are character-weighted averages of token probabilities. Both models cover the full input.

## CPU time, memory, and weight files

We scored the 48 evaluation paragraphs (132 to 274 tokens per paragraph with the passage tokenizer) on an Intel Xeon 6975P-C. Each model family ran in its own process on six separate physical cores, with the weights on local disk. Elapsed time includes loading all checkpoints and writing the predictions. Peak RAM is the maximum resident memory of the process. This run used PyTorch 2.6.0 and Transformers 4.53.2.

| Model folder | Checkpoints | Weight files (GB) | Time for 48 passages (s) | Peak RAM (GiB) |
| --- | ---: | ---: | ---: | ---: |
| [`coral/`](https://huggingface.co/Deslopper/deslopper-models/tree/main/models/coral) | 5 | 3.68 | 134.2 | 2.31 |
| [`mll/`](https://huggingface.co/Deslopper/deslopper-models/tree/main/models/mll) | 5 | 3.68 | 134.5 | 2.34 |
| [`soft-crf/`](https://huggingface.co/Deslopper/deslopper-models/tree/main/models/soft-crf) | 1 | 0.74 | 47.4 | 2.03 |
| [`staged/`](https://huggingface.co/Deslopper/deslopper-models/tree/main/models/staged) | 1 | 0.74 | 40.9 | 2.03 |
| [`scalar/`](https://huggingface.co/Deslopper/deslopper-models/tree/main/models/scalar) | 5 | 3.68 | 62.6 | 2.12 |
| [`expanded/`](https://huggingface.co/Deslopper/deslopper-models/tree/main/models/expanded) | 3 | 2.21 | 102.8 | 2.31 |
| [`ranker/`](https://huggingface.co/Deslopper/deslopper-models/tree/main/models/ranker) | 5 | 3.68 | 136.7 | 2.33 |

The checkpoint sizes exclude **0.38 GB** shared by all families in `models/base/`. All model files together occupy **18.79 GB**. Repeat `--model` to run multiple downloaded families. To install all seven with checksum verification, use the command below. With a new Hugging Face cache, allow about **38 GB** for the cached download and the verified local copy.

```bash
deslopper fetch models --repo Deslopper/deslopper-models --revision 79b85c2a5e987d15a36beaac1d6bcef03fa53c75
```

[Weight files and SHA-256 checksums](https://huggingface.co/Deslopper/deslopper-models/blob/main/models/manifest.json) · [Benchmark results](https://huggingface.co/Deslopper/deslopper-models/blob/main/evaluation/released-models.json)

## Authors, citation, and licenses

Siva Rajesh Kasa (lead author), Santhosh Kumar Kasa, and Owais Makroo. The authors offer the Deslopper detector weights under the Deslopper Noncommercial License 1.0. Commercial use is prohibited under this license. These same weights were previously released under Apache 2.0, and that grant remains valid. Microsoft’s base files retain their MIT license. [Current license](LICENSE) · [Earlier Apache-licensed revision](https://huggingface.co/Deslopper/deslopper-models/tree/ef13ae1510612bc8568e46c126275eb0e669466f) · [Microsoft license](https://huggingface.co/Deslopper/deslopper-models/blob/main/licenses/DeBERTa-LICENSE.txt) · [GitHub Issues](https://github.com/deslopper/deslopper/issues)

### Citation

[Deslopper, arXiv:2612.41139](https://arxiv.org/abs/2612.41139)

```bibtex
@misc{kasa2026deslopper,
      title={Deslopper},
      author={Siva Rajesh Kasa and Santhosh Kumar Kasa and Owais Makroo},
      year={2026},
      eprint={2612.41139},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2612.41139},
}
```

[Download BibTeX](https://huggingface.co/Deslopper/deslopper-models/resolve/main/CITATION.bib?download=true).
