# Deslopper

- **Live Web App (58 fields, Zero retention):** [https://deslopper.ai](https://deslopper.ai/)
- **Project Page & Paper (`arXiv:2612.41139`):** [https://deslopper.github.io](https://deslopper.github.io/) · [Paper PDF](https://deslopper.github.io/paper/)
- **Hosted Beta API & Agent Rewriting Skill:** [Request a free beta API key](https://forms.gle/aEmgmcxthP8ecQwQ8) · [Lightweight PyPI CLI (`pip install deslopper`)](https://pypi.org/project/deslopper/)

Deslopper analyzes complete documents and revises them through coarse-to-fine revision. It runs five ordered passes from argument structure, grounded clarification, and discourse flow down to sentence construction and word choice while checking scientific commitments against the source.

This release is for noncommercial use only. [License](LICENSE)

## Install

Deslopper requires Python 3.11 or 3.12. The Python package is platform independent. Automated checks cover Linux, macOS, and Windows. Large language-analysis dependencies may have platform-specific upstream availability.

```text
git clone https://github.com/deslopper/deslopper.git
cd deslopper
python -m pip install ".[analysis,hub]"
```

On macOS, you can install the analysis package, reference data, and language models together. From the cloned repository, run

```sh
bash scripts/install-macos.sh --codex
source .venv/bin/activate
```

Omit `--codex` to install Deslopper alone. The script uses Python 3.11 or 3.12 and keeps the package in `.venv`. On Apple Silicon the analysis package uses PyTorch 2.10.0. The six analysis checkpoints total about 6.6 GB. The language parsers and Python packages require additional space. You can rerun the script after a download fails.

If Terminal cannot find the Codex CLI, the script checks the Codex and ChatGPT application bundles. For a different location, set `CODEX_BIN` to the executable’s full path. You can also install the standalone CLI. [Codex CLI installation](https://developers.openai.com/codex/cli/)

For an existing installation, `deslopper doctor` checks dependencies and local language resources. Run `deslopper doctor --deep` to exercise the parsers on a sample paragraph. Progress appears in the terminal, and the JSON report lists initialization errors by component.

For manual installation, download the reference paragraphs and linguistic data from the [public corpus](https://huggingface.co/datasets/Deslopper/deslopper-corpus).

```text
deslopper fetch corpus --repo Deslopper/deslopper-corpus --revision 622acc1f94eee95a65f1ba76aefcd25cb9607be0
deslopper fetch evidence --repo Deslopper/deslopper-corpus --revision 622acc1f94eee95a65f1ba76aefcd25cb9607be0
```

To use the [seven optional local models](https://huggingface.co/Deslopper/deslopper-models), install their Python dependencies and download the weights (18.8 GB).

```text
python -m pip install ".[detectors]"
deslopper fetch models --repo Deslopper/deslopper-models --revision 91094cf8947895541a9515c33fb66033e6f54174
```

A GPU is optional. CPU execution is supported.

## First setup

Choose which writing Deslopper should use as its reference.

```text
deslopper setup --reference-mode academic_ml
```

To keep a private user corpus alongside the academic ML reference:

```text
deslopper setup --reference-mode combined   --user-corpus reference-papers   --user-reference .deslopper/user.sqlite   --user-calibration .deslopper/user-calibration.json
```

The three reference modes are:

* `academic_ml`: use the published academic ML calibration and pre-2023 examples.
* `user`: calibrate the score and retrieve examples from the user's documents.
* `combined`: report both references and average their six category scores.

User documents remain on the user's machine.

## Revise a complete document

```text
deslopper rewrite paper.txt   --provider PROVIDER   --model MODEL   --reference-corpus pre2023.jsonl   --work-dir deslopper-run   --output revised-paper.txt   --report revised-paper.json
```

The editor analyzes the complete document once, revises sections in order, and retains the complete current document as context. Each section passes through argument structure, grounded clarification, discourse flow, sentence construction, and word choice. Rerunning with the same work directory resumes completed passes.

The run directory contains source sections, findings, retrieved human examples, each pass, final sections, progress records, model-call accounting, `report.json`, and `report.md`.

## Local analysis

```text
deslopper analyze paragraph.txt analysis.json --paper paper.txt --original paragraph.txt
deslopper score paragraph.txt score.json
deslopper retrieve "comparison of prediction error" --role comparison --out examples.json
deslopper usage "training sample"
```

The slop index uses 162 linguistic features in six categories: word choice, syntax and clause structure, discourse and paragraphs, punctuation and formatting, rhythm and readability, and discourse trees.

## Optional local models

The optional package contains seven Deslopper model families: Scalar, CORAL, MLL, Expanded, Ranker, Soft CRF, and Staged. They estimate Pangram-like passage or span outputs locally. They do not choose the revision and do not establish authorship. See the [model card](https://huggingface.co/Deslopper/deslopper-models) for a single-model quickstart, prediction errors on public ML papers, CPU times, and memory requirements.

SlopTotal is not redistributed. Its original repository may be used separately.

## Reference corpus

The public reference corpus contains 9,429 paragraphs from 268 papers whose recorded licenses are CC BY 4.0 or CC0. It includes paper-level attribution and source links.

This exact 9,429-paragraph database was created for public reference retrieval and installation tests. It did not train the seven local models and was not an evaluation dataset. The research editor retrieved examples from the larger pre-2023 source collection from which this redistributable subset was drawn.

The Archiewood claudeisms collection is linked but not redistributed:
https://github.com/archiewood/claudeisms

## Public evaluation

The seven local models are reported on two public academic ML datasets scored by Pangram 4.1:

* 24 paragraphs from pre-2023 ML papers, all labeled Human.
* 24 paragraphs from reviewer-flagged ICLR 2027 submissions, with 22 AI, 1 Mixed, and 1 Human.

## Privacy

Deslopper sends no telemetry. Reference indexes, findings, scores, and saved revisions remain local. A hosted model provider receives the document and evidence sent through that provider's API. Review the provider's terms before processing confidential text.

Project support uses GitHub Issues:
https://github.com/deslopper/deslopper/issues

## Authors

* Siva Rajesh Kasa, lead author
* Santhosh Kumar Kasa
* Owais Makroo

## Citation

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

[Download BibTeX](CITATION.bib).

## Licenses

Starting with 0.4.0rc2, the authors offer their code, plugins, detector weights, documentation, and original corpus-level material under the Deslopper Noncommercial License 1.0. Commercial use is prohibited, including internal evaluation or training to develop a commercial product. Earlier releases and grants remain available under their original terms. The reference papers, published Deslopper paper, and third-party components retain their respective licenses. [License](LICENSE) · [Data licenses](DATA_LICENSE.md) · [Notices](NOTICE)
