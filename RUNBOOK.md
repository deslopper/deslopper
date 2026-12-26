# Deslopper runbook

## Install and verify

1. Create a Python 3.11 or 3.12 virtual environment.
2. Install `deslopper[analysis]`.
3. Run `deslopper setup` with the selected reference mode.
4. Restore the corpus, evidence, and language-analysis assets.
5. Run `deslopper verify` and `deslopper doctor --deep`.
6. Install the same native plugin directory in Codex, Claude Code, or Antigravity.

Local model scores are optional. Install `deslopper[detectors]`, download the seven-model asset group, enable detectors in the project configuration, and rerun `deslopper verify --group models`.

### macOS troubleshooting

| Symptom | What to do in the active virtual environment |
| --- | --- |
| PyTorch reports a missing `torch.jit.script` on Apple Silicon | Run `python -m pip install "torch==2.10.0"` and restart Deslopper. |
| spaCy cannot load an English model | Run `python -m spacy download en_core_web_sm` and `python -m spacy download en_core_web_trf`. |
| NLTK cannot find a corpus | Run `python -m nltk.downloader -e wordnet cmudict stopwords`. |
| NLTK reports `CERTIFICATE_VERIFY_FAILED` | Run `python -m pip install --upgrade certifi`, then `export SSL_CERT_FILE="$(python -m certifi)"` in the same terminal. If you use an organizational certificate bundle, set `SSL_CERT_FILE` to that bundle instead. |
| The RST parser cannot import `isanlp` | Install the analysis dependencies from the current checkout with `python -m pip install ".[analysis]"`. This installs both ISA NLP and its RST parser. |
| The Codex CLI is outside Terminal’s search path | Run `CODEX_BIN="/full/path/to/codex" bash scripts/install-macos.sh --codex` from the checkout. |

## Complete-document run

Use one durable work directory per document. Do not reuse it for different source bytes.

```text
deslopper rewrite INPUT --provider PROVIDER --model MODEL --reference-corpus REFERENCE.jsonl --work-dir RUN_DIRECTORY --output REVISED_DOCUMENT --report REPORT.json
```

A complete run has five saved passes per section, final section files, `report.json`, `report.md`, a progress log, and a model-call ledger. The summary must say `complete: true`.

## Resume

Rerun the same command with the same input and work directory. Give new top-level output and report paths if the previous command already created them. Completed section passes are reused when their input hashes match.

If one source document cannot be decoded, convert it to UTF-8 text and rerun only that document. Do not delete completed work from other documents.

## User reference calibration

Place one UTF-8 text file per reference document in a directory. Separate paragraphs with blank lines. Use at least 20 complete paragraphs.

```text
deslopper calibrate REFERENCE_DIRECTORY user-calibration.json
```

Calibration retains the published feature definitions, directions, and correlation groups. It refits the expected value conditioned on paragraph length and the residual scale for each feature. Features with insufficient coverage or variation are named in the output.

## Release checks

1. Build the wheel and source archive from a clean checkout.
2. Run unit tests on Linux, macOS, and Windows with Python 3.11 and 3.12.
3. Run fresh-install analysis, retrieval, calibration, and fake-provider whole-document tests.
4. Run the seven-model smoke test on CPU.
5. Confirm that SlopTotal files and Archiewood list contents are absent.
6. Confirm that every distributed corpus paper is CC BY 4.0 or CC0 and has attribution.
7. Scan the wheel and source archive for private paths, internal domains, private chat text, credentials, and raw email addresses.
8. Generate SHA256 manifests.
9. Review the local release candidate before uploading to GitHub or Hugging Face.
10. Use the [arXiv BibTeX for Deslopper](https://arxiv.org/bibtex/2612.41139) for the release, Hugging Face cards, and project website.
