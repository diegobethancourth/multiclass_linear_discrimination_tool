# RAS 585 — Team 4 — WS2 Model Development (Antonio Vallarino)

Topic 8: Multiclass Linear Discrimination, UCI Dry Bean dataset.

## Contents
| Path | What it is |
|---|---|
| `code/02_model_development.py` | All WS2 experiments (E0–E7), model selection, frozen models. Reads WS1 **Train/Validation only**. |
| `code/01_reproduce_ws1_split.py` | Regenerates the frozen WS1 split from the UCI ARFF and checks it against the WS1 CSVs (suggested addition to WS1). |
| `outputs/results/` | One CSV per experiment, plus all 145 configurations and Validation predictions. |
| `outputs/figures/` | All figures used in the technical report. |
| `outputs/model/` | Frozen pipelines (`.joblib`) and `model_card.json`. |

## Run
```bash
pip install scikit-learn==1.9.1 pandas numpy scipy matplotlib joblib
python code/01_reproduce_ws1_split.py --arff DryBeanDataset/Dry_Bean_Dataset.arff --frozen-dir 02_Datasets   # optional check
python code/02_model_development.py --data-dir 02_Datasets --out-dir outputs                                   # ~12 min, 2 cores
```
`02_Datasets` is the folder of the same name in the WS1 handoff ZIP. The seed is 42 everywhere.

## Result (Validation)
* Selected model: one-vs-one L2 logistic regression, C = 100, standard scaling. Accuracy 0.925, macro-F1 0.935 (5-fold CV on Train: 0.938 ± 0.002).
* Multinomial softmax (C = 100): 0.932, not significantly different (McNemar p = 0.33).
* Best LDA (shrinkage 0.6): 0.920. Gaussian NB baseline: 0.908. Majority class: 0.059.

## For WS3 (Dang) — single final Test evaluation
```python
import joblib, pandas as pd
FEATURES = [...]  # the 16 WS1 feature names, in WS1 order
test = pd.read_csv('02_Datasets/DryBean_Test.csv')
for f in ['ws2_selected_pipeline', 'ws2_multinomial_logreg_pipeline',
          'ws2_best_lda_pipeline', 'ws2_baseline_gaussian_nb_pipeline']:
    pipe = joblib.load(f'outputs/model/{f}.joblib')
    y_hat = pipe.predict(test[FEATURES])   # RAW features: each pipeline holds its own Train-fitted scaler. Do not refit.
```
The models are locked. Test results must not lead to any further tuning.
Load `.joblib` files only from this trusted package and with scikit-learn 1.9.x.
