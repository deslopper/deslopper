---
name: deslopper
description: Analyze and revise a complete document through coarse-to-fine revision while preserving its scientific content.
license: LicenseRef-Deslopper-Noncommercial-1.0
metadata:
  version: "0.4.0rc2"
---

# Deslopper

Use the installed `deslopper` command. All clients call the same local implementation.

## First use

Ask the user these questions once, then save the answers with `deslopper setup`.

1. Which reference writing should Deslopper use?
   - `academic_ml` uses the published academic ML reference.
   - `user` uses the user's local reference papers.
   - `combined` uses both and reports both scores.
2. Should Deslopper download the optional seven-model local scoring package? A GPU is not required.

For `user` or `combined`, ask for the directory containing the user's public or private reference papers. The files remain local. Run setup with paths for the private index and calibration. Do not ask these questions again when a project configuration already exists.

The optional Archiewood list is not redistributed. Its source is https://github.com/archiewood/claudeisms.

## Complete-document revision

1. Run `deslopper doctor --deep`. Report a missing dependency plainly.
2. Read the complete input document. Never send isolated sentences through the product.
3. Run `deslopper analyze INPUT OUTPUT.json` to save the complete linguistic findings and the six-category slop index.
4. Run `deslopper rewrite INPUT --provider PROVIDER --model MODEL --reference-corpus CORPUS.jsonl --work-dir RUN --output REVISED --report REPORT.json`.
5. The editor works through five ordered passes from argument structure, grounded clarification, and discourse flow down to sentence construction and word choice. It edits sections sequentially while retaining the complete document as context.
6. Return the revised document and the concise summary from the run report. Name any section that remains incomplete. Do not substitute a manual sentence rewrite for a failed command.

## Outputs

The run directory contains the source, findings, retrieved human examples, each pass, the final text for every section, a call ledger, progress records, `report.json`, and `report.md`. Rerunning with the same run directory resumes completed passes.

AI detector scores do not select the text. The seven local models are optional measurements available through `deslopper detect`.

This release is for noncommercial use only. [License](https://github.com/deslopper/deslopper/blob/v0.4.0rc2/LICENSE)
