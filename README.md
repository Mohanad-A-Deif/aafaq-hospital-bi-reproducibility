# Taxonomy-Guided Arabic QA: AAFAQ Classification and Controlled Generation, with a Synthetic Hospital BI Case Study

Code, data splits, item-level model outputs and the synthetic hospital business intelligence (BI) question set for the paper

> **Taxonomy-Guided Arabic Question Answering: Multi-Task Classification and an Evaluation of Controlled Generation on the AAFAQ Benchmark and a Synthetic Hospital Business Intelligence Case Study**
> M. A. Deif, M. A. Hafez, N. Metawa, A. I. Al Ali, M. Elhoseny.

The repository covers three parts of the study:

1. **Multi-task taxonomy classification** on AAFAQ (ten dimensions): AraBERT, BiLSTM, TF-IDF + logistic regression and a majority baseline, on a question-grouped split with three seeds.
2. **Taxonomy-conditioned answer generation** with AraT5 on AAFAQ (Setting A), zero-shot on the hospital BI questions (Setting B) and after in-domain fine-tuning on the BI questions (Setting C), with no labels, AraBERT-predicted labels and gold labels.
3. **Deterministic rule-based checkers** for answer form, temporal scope, purpose and value on the BI questions, and the statistical analysis that produces every table and figure in the paper.

All results in the paper are computed from the item-level outputs in `outputs/` by the scripts in `scripts/`. The checkers score each answer from its text and the case metadata only.

## Repository structure

```text
.
├── data/
│   ├── README.md                     how to obtain AAFAQ and place it in data/aafaq/
│   ├── case_study/
│   │   └── hospital_bi_case_study_aafaq_compatible.csv   1,000 synthetic BI questions
│   └── splits/
│       ├── aafaq_split_ids.json      AAFAQ train/val/test question IDs (4,000/495/514)
│       └── bi_split.json             BI in-domain split (600/200/200)
├── src/aafaq_bi/checkers.py          rule-based checkers (form, time, purpose, value)
├── experiments/                      training and inference
│   ├── common.py                     normalisation, grouped split, metrics
│   ├── run_classical.py              Majority and TF-IDF + LR (CPU)
│   ├── run_bilstm.py                 multi-task BiLSTM (CPU)
│   ├── run_arabert.py                multi-task AraBERT (GPU)
│   ├── run_generation.py             AraT5, Settings A and B (GPU)
│   ├── run_bi_finetune.py            AraT5, Setting C (GPU)
│   └── aggregate_classification.py
├── scripts/                          analysis and figures (CPU, no training)
│   ├── final_analysis.py             all main tables -> outputs/final_tables/
│   ├── extra_tables.py               per-class F1 and chrF by answer type
│   ├── check_references.py           checker ceiling on the reference answers
│   ├── figstyle.py
│   ├── fig1_overview.py
│   ├── fig2_fig4_classification_and_transfer.py
│   ├── fig3_classification_errors.py
│   └── fig5_bi_label_effect.py
├── notebooks/GPU_Experiments_Colab.ipynb   GPU runs on Google Colab
├── outputs/
│   ├── classification/               test predictions per model and seed, BI label predictions
│   ├── generation/seed{13,42,2026}/  generated answers, Settings A and B
│   ├── bi_finetune/seed*_{none,full}/  generated answers and checker scores, Setting C
│   └── final_tables/                 tables reported in the paper
├── tests/test_checkers.py
├── DATA_CARD.md
└── CITATION.cff
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # analysis, checkers, figures, CPU baselines
pip install -r requirements-gpu.txt  # AraBERT and AraT5 experiments
```

The AAFAQ benchmark is not redistributed here. Download it from its original publication and save it as `data/aafaq/AAFAQ_Dataset.csv` (see `data/README.md`). The hospital BI set is included.

## Reproducing the tables and figures (CPU, a few minutes)

The item-level outputs of all runs are included, so every reported number can be recomputed without a GPU:

```bash
python scripts/check_references.py        # checker ceiling: form 85.4%, time/purpose/value 100%
python scripts/final_analysis.py          # Tables 7-10 and the transfer/label-shift tables
python scripts/extra_tables.py            # per-class F1, chrF by answer type
mkdir -p figures
python scripts/fig1_overview.py figures
python scripts/fig2_fig4_classification_and_transfer.py figures
python scripts/fig3_classification_errors.py figures
python scripts/fig5_bi_label_effect.py figures
pytest -q
```

| Output file (`outputs/final_tables/`) | Content in the paper |
|---|---|
| `T_cls_overall.csv`, `T_cls_bootstrap.csv` | Classification results and paired bootstrap CIs |
| `T_cls_perhead.csv`, `T_cls_perclass.csv` | Macro-F1 per dimension (Fig. 2), per-class F1 (Fig. 3b) |
| `T_gen_aafaq_and_zeroshot.csv`, `T_gen_aafaq_paired.csv` | Setting A (AAFAQ generation) and Setting B (zero-shot BI) |
| `T_gen_by_answertype.csv` | chrF change by answer type |
| `T_bi_transfer.csv`, `T_bi_labelshift.csv` | AraBERT on BI labels and label-distribution shift (Fig. 4) |
| `T_bi_indomain.csv`, `T_bi_indomain_mcnemar.csv`, `T_bi_pred_by_purpose.csv` | Setting C (in-domain BI) and McNemar tests (Fig. 5) |
| `BI_dataset_structure.json` | Template and label statistics of the BI set |

## Re-running the experiments

CPU baselines (the first command also writes the grouped split, identical to `data/splits/aafaq_split_ids.json`):

```bash
python experiments/run_classical.py data/aafaq/AAFAQ_Dataset.csv outputs/classification
python experiments/run_bilstm.py   data/aafaq/AAFAQ_Dataset.csv outputs/classification 13,42,2026
```

GPU runs (NVIDIA T4, 16 GB; see `notebooks/GPU_Experiments_Colab.ipynb`):

```bash
BI=data/case_study/hospital_bi_case_study_aafaq_compatible.csv
python experiments/run_arabert.py --data data/aafaq/AAFAQ_Dataset.csv --out outputs/classification --bi $BI --seeds 13,42,2026
python experiments/aggregate_classification.py data/aafaq/AAFAQ_Dataset.csv outputs/classification
python experiments/run_generation.py --data data/aafaq/AAFAQ_Dataset.csv --bi $BI --cls outputs/classification \
       --out outputs/generation/seed13 --seeds 13 --bs 8 --accum 2 --bertscore
python experiments/run_bi_finetune.py --bi $BI --cls outputs/classification --out outputs/bi_finetune/rerun \
       --seeds 13,42,2026 --bs 8 --accum 2
```

Repeat `run_generation.py` for seeds 42 and 2026. Settings, hyper-parameters and seeds are listed in Table 6 of the paper. GPU results can differ slightly from the stored outputs because of non-deterministic CUDA kernels.

## Models

| Component | Checkpoint |
|---|---|
| Classifier | `aubmindlab/bert-base-arabertv02` |
| Generator | `UBC-NLP/AraT5v2-base-1024` |

Generator input: `سؤال: <question> | سياق: <evidence> | <label name>: <label value> | ...`, with no labels, the answer-type label, answer type + temporal context, answer type + temporal context + purpose, or the full set of five labels.

## Rule-based checkers

`src/aafaq_bi/checkers.py` implements the rules described in the paper:

| Criterion | Passes when |
|---|---|
| Value | the recorded synthetic value appears in the answer |
| Time | the requested time scope appears and no other time scope is introduced |
| Answer form | value plus: unit (numeric/quantity); risk label or explicit yes/no (yes/no); metric and department named (short sentence); explanatory connective (reasoned explanation) |
| Purpose | value plus: risk label (reporting); action or recommendation marker (decision support) |
| Combined | form, time and purpose all pass |

## Human evaluation

The blinded human evaluation (three Arabic language specialists and two hospital-management experts, 60 decision-support items) is described in the paper. Individual ratings are not included in this repository and are available from the corresponding authors on reasonable request.

## Data and licence

The hospital BI set is synthetic: it contains no patient-level data, clinical records, real hospital records or identifiable institutional information. See `DATA_CARD.md`. Code and data in this repository are released under the MIT licence. AAFAQ is distributed by its authors under its own terms.

## Citation

If you use this repository, please cite the paper and the AAFAQ benchmark (see `CITATION.cff`).

## Contact

Mohanad A. Deif (mabdelhamid@sharjah.ac.ae) and Amel Ibrahim Al Ali (aialali@sharjah.ac.ae), University of Sharjah.
