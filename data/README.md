# Data

| Path | Content | Included |
|---|---|---|
| `case_study/hospital_bi_case_study_aafaq_compatible.csv` | 1,000 synthetic hospital BI questions (see `../DATA_CARD.md`) | yes |
| `splits/aafaq_split_ids.json` | AAFAQ question IDs of the train/validation/test split (4,000/495/514) | yes |
| `splits/bi_split.json` | BI case IDs of the in-domain split (600/200/200) | yes |
| `aafaq/AAFAQ_Dataset.csv` | AAFAQ benchmark | no, see below |

## AAFAQ benchmark

AAFAQ is an external benchmark and is not redistributed here. Obtain it from its original publication:

M. E. Abdelaziz, M. A. Deif, S. A. Algamdi and R. Elgohary, "A Benchmark Arabic Dataset for Arabic Question Classification using AAFAQ Framework," *Scientific Data*, 12, 1444 (2025).

Save the CSV file as `data/aafaq/AAFAQ_Dataset.csv`. The version used in the paper has 5,009 questions and 16 columns; the scripts use `QuestionID`, `QuestionText`, `AnswerSourceText`, `Answer` and the taxonomy columns.

The AAFAQ split is grouped by normalised question text (seed 2026), so duplicated questions never appear in two splits. `experiments/run_classical.py` recreates it and writes `outputs/classification/split_ids.json`, identical to `splits/aafaq_split_ids.json`.
