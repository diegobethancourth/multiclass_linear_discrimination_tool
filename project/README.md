# RAS 585 — Team 4 — Final Project (Topic 8)
## Multiclass Linear Discrimination of Dry Bean Varieties

Course: RAS 585 Machine Learning and Artificial Intelligence, Fall 2026 — Instructor: Dr. Shenghan Guo
Team 4: Abraham Santamaria (WS1) · Antonio Vallarino (WS2) · Dang Minh Huynh (WS3) · Diego Bethancourth Gamboa (WS4)

> **Status (2026-12-02):** all four workstreams are complete. The selected model scores **Test macro-F1 0.936**
> (accuracy 0.922) on the single, locked Test evaluation.

---

### 1. Required software

Tested with Python 3.13 and the package versions below (WS2, WS3 re-run and WS4). WS1 was prepared with Python 3.12.10 and NumPy 2.4.2.
WS3 ran first with scikit-learn 1.8.0; the Test run was repeated with 1.9.1 and every metric and prediction matched
(`outputs/ws3_rerun/`).

```bash
pip install scikit-learn==1.9.1 pandas==3.0.5 numpy==2.5.3 scipy matplotlib joblib
```

The frozen `.joblib` pipelines need scikit-learn 1.9.x. Load them only from this package.

### 2. Data access

* Source: M. Koklu and I. A. Ozkan, *Dry Bean Dataset*, UCI Machine Learning Repository, 2020.
  https://doi.org/10.24432/C50S4B (file `DryBeanDataset/Dry_Bean_Dataset.arff` inside the UCI ZIP).
* `data/` holds the frozen WS1 partitions used by every script:
  the de-duplicated table (13,543 rows; in this repository at `../data/DryBean_13543.csv`, or rebuilt with `code/01_reproduce_ws1_split.py`), `DryBean_Train.csv` (9,480), `DryBean_Validation.csv` (2,031),
  `DryBean_Test.csv` (2,032). The 16 features keep their original names, including `AspectRation`.
* `DryBean_Test.csv` is used **only** by `03_final_evaluation.py --partition test --confirm-locked` (WS3), after the models were locked.
* To rebuild the partitions from the UCI file: `python code/01_reproduce_ws1_split.py --arff <path>/Dry_Bean_Dataset.arff --frozen-dir data`
  (removes the 68 exact duplicates, then makes a stratified 70/30 split followed by a 50/50 split, all with seed 42).

### 3. File organization

| Path | Content | Owner |
|---|---|---|
| `report/` | Final report (`.docx` with native Word equations, plus the `.pdf`) | WS4 |
| `slides/` | Final slides: interactive animated `.html` to present (PageDown/PageUp or a wireless presenter, F5 full screen, B blank, T timer, S speaker window) and the `.pdf` for Canvas; presentation script (Diego + Dang) | WS4 |
| `code/ws1/` | `WS1_DryBean_EDA.ipynb` (and the executed copy), `ws1_scaling_pipeline.py` | WS1 |
| `code/01_reproduce_ws1_split.py` | Regenerates the frozen split from the UCI ARFF and checks it | WS2 |
| `code/02_model_development.py` | Experiments E0–E7 (145 configurations), model selection, frozen pipelines; reads Train/Validation only | WS2 |
| `code/03_final_evaluation.py` | Verifies all Validation results, then evaluates the 4 frozen pipelines once on Test (no refit) | WS3 |
| `code/03_optional_presentation_figure.py` | Optional per-class F1 heatmap from the WS3 result CSVs | WS3 |
| `code/04_generalizability.py` | G1 split sensitivity (Train+Validation only), G2 same workflow on Wine and Digits | WS4 |
| `code/05_ws4_figures.py` | Report/slide figures drawn from the CSV outputs | WS4 |
| `outputs/ws1_eda/` | EDA figures and tables | WS1 |
| `outputs/ws2/` | `results/` (one CSV per experiment), `figures/`, `model/` (4 frozen pipelines + `model_card.json`) | WS2 |
| `outputs/ws3/` | `results/` (Test metrics, per-class, confusion matrix, error pairs, McNemar, predictions, audit), `figures/`, `inputs/` (WS2 reference results, split manifest) | WS3 |
| `outputs/ws3_rerun/` | Repeat of the Test run with scikit-learn 1.9.1: identical to WS3 | WS4 |
| `outputs/ws4_generalizability/` | G1 and G2 result tables | WS4 |
| `outputs/ws4_figures/` | Unified figures W0–W10 (W7–W10 drawn from the WS3 CSVs) | WS4 |

### 4. Execution order

Run from the package root. Seed 42 everywhere.

```bash
# 0. optional: rebuild and check the frozen split
python code/01_reproduce_ws1_split.py --arff DryBeanDataset/Dry_Bean_Dataset.arff --frozen-dir data

# 1. WS2 experiments (~12 min on 2 CPU cores; Train/Validation only)
python code/02_model_development.py --data-dir data --out-dir outputs/ws2

# 2. WS3: verify the Validation results, then the single Test evaluation (already run; re-running reproduces it)
python code/03_final_evaluation.py --data-dir data --model-dir outputs/ws2/model \
       --reference-dir outputs/ws3/inputs/ws2_reference --manifest outputs/ws3/inputs/split_manifest.json \
       --out-dir outputs/ws3 --partition validation
python code/03_final_evaluation.py --data-dir data --model-dir outputs/ws2/model \
       --reference-dir outputs/ws3/inputs/ws2_reference --manifest outputs/ws3/inputs/split_manifest.json \
       --out-dir outputs/ws3 --partition test --confirm-locked

# 4. WS4 generalizability (~15 s; does not read Test)
python code/04_generalizability.py --data-dir data --out-dir outputs/ws4_generalizability

# 5. WS4 figures
python code/05_ws4_figures.py --ws1-eda outputs/ws1_eda --ws2-results outputs/ws2/results \
       --ws3-results outputs/ws3/results --ws4-results outputs/ws4_generalizability --out-dir outputs/ws4_figures
```

The EDA notebook `code/ws1/WS1_DryBean_EDA.ipynb` runs on its own with `data/`.

### 5. Main results

| Model | Val. macro-F1 | **Test accuracy** | **Test macro-F1** |
|---|---|---|---|
| **Selected: one-vs-one L2 logistic regression, C = 100** | 0.935 | **0.922** | **0.936** |
| Multinomial logistic, C = 100 | 0.932 | 0.923 | 0.936 |
| LDA, shrinkage 0.6 | 0.920 | 0.905 | 0.920 |
| Gaussian Naive Bayes (baseline) | 0.908 | 0.894 | 0.904 |

McNemar on Test: selected vs LDA p = 2.2 × 10⁻⁴, vs Gaussian NB p = 8.6 × 10⁻⁸, vs multinomial p = 1.00 (tied).
DERMASON ↔ SIRA confusions are 83 of the 158 Test errors (52.5%).

### 6. Contribution statement

| Member | Workstream | Contribution |
|---|---|---|
| Abraham Santamaria | WS1 — Data preparation & EDA | Data verification and checksum, de-duplication, EDA notebook and figures, fixed stratified split, Training-only scaling, WS1 documentation |
| Antonio Vallarino | WS2 — Model development | Independent audit of WS1, split-reproduction script, experiments E0–E7, model selection, frozen pipelines, WS1/WS2 technical notes |
| Dang Minh Huynh | WS3 — Evaluation & interpretation | Evaluation program with Validation verification checks, single Test evaluation of the locked pipelines, McNemar tests, class-specific error analysis, report Section 3.9 and the Test slides |
| Diego Bethancourth Gamboa | WS4 — Generalizability & integration | Generalizability analysis (report Section 4.5), digital twin and live feature demo, reproduction check of the Test run with scikit-learn 1.9.1, unified figures, final report, slides, study video, README and submission |

