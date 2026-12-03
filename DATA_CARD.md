# Data card: synthetic Hospital BI question set

File: `data/case_study/hospital_bi_case_study_aafaq_compatible.csv` (1,000 rows, UTF-8 CSV, Arabic text).

## Purpose

The set is used to test taxonomy-conditioned Arabic answer generation in an operational reporting and decision-support setting: whether AAFAQ-trained classifiers and generators transfer to BI questions, and whether a generator fine-tuned on BI questions follows the taxonomy labels it receives. It is suited to testing control behaviour and label transfer. It is not suited to estimating answer quality on real hospital questions, and results on it do not demonstrate improved hospital decision-making or clinical impact.

## Privacy

All records are synthetic. The set contains no patient-level data, clinical records, real hospital records, real dashboard queries or identifiable institutional information.

## Construction

1. **Operational record.** Each case starts from a synthetic record with five fields: department (10), operational metric (10), numerical value and unit, time scope, and risk status (high 34.9%, medium 33.9%, low 31.2%). The metrics are standard hospital operations indicators (bed occupancy, length of stay, emergency waiting time, laboratory and radiology turnaround time, pharmacy delay, surgery cancellation rate, no-show rate, staff workload, resource utilisation).
2. **Evidence statement.** The record is verbalised as a short Arabic evidence statement reporting the department, metric, value, time scope and risk status. The statement begins and ends with fixed sentences stating that the record is synthetic. These sentences are removed from the model input in the in-domain experiments (`experiments/run_bi_finetune.py`).
3. **Question.** An Arabic question is produced from one of 123 question templates. The template fixes the expected answer form, the BI purpose and the temporal context.
4. **Reference answer.** The reference answer is produced from one of six answer templates. Each question template maps to exactly one answer template.
5. **Labels.** Each case carries AAFAQ-compatible taxonomy labels (answer type, intent, cognitive level, temporal context, purpose context and the other AAFAQ fields), used as gold conditioning labels.

Distribution: expected answer form: short explanatory sentence 35.2%, numerical value with unit 30.3%, reasoned explanation 15.9%, yes/no with rationale 15.8%, quantity with unit 2.8%. BI purpose: decision support 66.9%, reporting 33.1%. Temporal context: present 26.2%, specific period 26.1%, future 24.2%, past 23.5%. These statistics are recomputed by `scripts/final_analysis.py` (`BI_dataset_structure.json`).

## Columns

| Column | Description |
|---|---|
| `case_id` | Case identifier (HBI-0001 ... HBI-1000) |
| `question_ar` | Arabic question |
| `department_code`, `department_ar` | Department (code, Arabic name) |
| `operational_metric`, `operational_metric_ar` | Operational metric (English, Arabic) |
| `synthetic_value`, `unit` | Synthetic value and unit |
| `risk_status` | Operational risk status (Arabic: high / medium / low) |
| `question_tool`, `question_tool_type`, `question_type`, `list`, `answer_type`, `intent`, `cognitive_level`, `subjectivity`, `temporal_context`, `purpose_context` | Question attributes (English codes) |
| `expected_time_scope` | Time scope string the answer must contain |
| `bi_purpose_target` | `reporting` or `decision_support` |
| `expected_answer_form` | Required answer form (five classes) |
| `reference_answer_ar` | Reference answer |
| `notes` | Synthetic-data note |
| `AAFAQ_QuestionID` ... `AAFAQ_Answer` | The same case in the AAFAQ schema: question text, AAFAQ taxonomy labels (Arabic), evidence statement (`AAFAQ_AnswerSourceText`) and reference answer |

## Splits

`data/splits/bi_split.json`: 600 training, 200 validation and 200 test case IDs, stratified by expected answer form (seed 2026). The zero-shot setting uses all 1,000 questions.

## Evaluation

`src/aafaq_bi/checkers.py` scores answers for value, time scope, answer form, purpose and the combination of form, time and purpose. On the 1,000 reference answers the rules give 100% for value, time and purpose and 85.4% for answer form; the 146 form failures are yes/no references that state the value and a recommendation without an explicit yes/no or the risk label (`scripts/check_references.py`).

## Licence

MIT (see `LICENSE`).
