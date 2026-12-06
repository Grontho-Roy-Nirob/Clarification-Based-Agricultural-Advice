# AGENTS.md

## What this repo is
A research experiment scaffold for a **clarification-based agricultural advice** system (rice cultivation, BRRI factsheets). It is not an application: `src/*.py`, `README.md`, `requirements.txt`, and `results/experiment_results.json` are all empty stubs. The populated `processed/*.json` files and `raw_pdfs/*.pdf` are the source of truth — implement the stubs against that data, don't look for behavior in the code.

## Entrypoints and pipeline
`src/` is a RAG pipeline whose dependency order is: `extract.py` (PDF → text) → `chunk.py` → `retrieve.py` → `generate.py` → `evaluate.py` (output goes to `results/experiment_results.json`). There is no package structure, `__init__.py`, test suite, CI, linter, or pinned dependency list, so use plain scripts and repo-relative paths.

## Data model (verified)
- `processed/documents.json`: 11 documents `S01`–`S11`; `document_id` matches a `raw_pdfs/Sxx_*.pdf` filename and each has `scenario_ids` linking to questions.
- `processed/questions.json`: 33 scenarios `SC01`–`SC33`, keyed by `scenario_id`; `source_ids` → document IDs.
- `processed/reference_answers.json`: 33 answers keyed by the same `scenario_id`; `supporting_source_ids` → document IDs.
- `processed/passages.json`: placeholder to be filled by extract/chunk (currently `passages: []`); `chunk_target_words` is min 200 / max 400.
- `processed/related_work.json`: bibliography only.
- Questions and answers are English glosses of the supplied questions, not original wording.

## Conventions that are easy to get wrong
- `expected_action` differs between files for the **same** scenarios: `questions.json` uses `answer` (13) / `clarify` (20); `reference_answers.json` uses `answer` (13) / `clarify_then_answer` (20). Treat `clarify` and `clarify_then_answer` as one class — expected behavior is to ask the clarification question (`expected_clarification_en` / `clarification_en`) first, then answer after the user replies. This is intentional, not corrupt data.
- `scenario_type`: `clear` (13) → answer directly; `missing_information` (11) and `ambiguous_description_or_timing` (9) → clarify.
- A few scenarios need multiple sources: SC19 = S06+S09, SC21 = S07+S11, SC25 = S07+S08. Retrieval and evaluation must handle multi-document support.
- Many answers are conditional (season Aus/Aman/Boro, crop stage, days after transplanting/sowing) and the clarifications pin these down. Preserve exact numbers and units (per bigha, cm, days, kg) when generating answers.

## Verification
No test runner or linter is configured. After implementing a stage, at minimum check that JSON still parses and that outputs cover all 33 scenario IDs and 11 document IDs.
