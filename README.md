# Multiclass Linear Discrimination Tool

**Live app:** https://diegobethancourth.github.io/multiclass_linear_discrimination_tool/

A browser app that runs the full multiclass linear discrimination workflow of the RAS 585 final project (Topic 8, UCI Dry Bean dataset) on **any bean dataset**, or any table of numeric features with one class column. Python (NumPy, pandas, scikit-learn) runs inside the page through Pyodide, so nothing is installed and the data never leaves your computer.

## What the app does

1. **Clean:** drops incomplete rows and removes exact duplicates **before** splitting.
2. **Split once:** stratified 70 / 15 / 15, seed 42. Every model is a `Pipeline(StandardScaler → classifier)` fitted on Training only.
3. **Compare on Validation:** LDA with covariance shrinkage; logistic regression (softmax, one-vs-rest, one-vs-one) over the inverse penalty C; a linear SVM; Gaussian Naive Bayes and majority-class baselines; QDA as the non-linear reference.
4. **Select:** highest Validation macro-F1 among the linear models (ties broken by accuracy).
5. **Test once:** the selected model, the best softmax, the best LDA and the baseline, with exact McNemar tests, a confusion matrix, per-class F1 and the most-confused pairs.

It answers the five Topic 8 questions for the uploaded data: feature scaling, regularization, multiclass formulations, linearity of the boundaries and class-specific errors.

On the Dry Bean data (`data/DryBean_13543.csv`) it reproduces the course result: one-vs-one logistic regression (C = 100), Test macro-F1 0.936, accuracy 92.2%, with SIRA ↔ DERMASON as 52.5% of the Test errors.

**Same analysis, different beans.** The workflow is identical for any bean dataset. The numbers are comparable to ours only if the 16 features were measured the same way (one top-down camera image per grain, pixels at the same distance); a new camera set-up gives new feature scales and needs its own run.

## Run it from the command line

```bash
pip install -r requirements.txt
python app/analysis.py data/DryBean_13543.csv            # writes results.json
python app/analysis.py my_beans.csv --target Class --full
```

## Repository contents

| Folder | Contents |
|---|---|
| `index.html`, `app/analysis.py` | The web app and the analysis module it runs (same file for the command line) |
| `data/` | The UCI Dry Bean data after removing 68 exact duplicates (13,543 grains) |
| `presentation/` | Interactive slides (HTML), slides (PDF), presenter script, study video, flashcards |
| `report/` | Final report (PDF and Word) |
| `project/` | The full course package: team code (WS1–WS4), frozen partitions, outputs and its own README with the contribution statement |

## Course

RAS 585 Machine Learning and Artificial Intelligence, Arizona State University, Fall 2026. Instructor: Shenghan Guo, Ph.D. Team 4: Abraham Santamaria, Antonio Vallarino, Dang Minh Huynh, Diego Bethancourth.

## Data and references

Koklu, M., & Ozkan, I. A. (2020). Multiclass classification of dry beans using computer vision and machine learning techniques. *Computers and Electronics in Agriculture, 174*, 105507. Dataset: UCI Machine Learning Repository, doi:10.24432/C50S4B (CC BY 4.0).
