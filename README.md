# Bean Classification Lab · Multiclass Linear Discrimination

A virtual laboratory for the RAS 585 final project (Topic 8, Team 4, Arizona State University). It reproduces the project's experiment on the UCI Dry Bean data and lets anyone change it: the formulation, the penalty, the scaling, the features, the camera and the data itself.

**Live tool:** https://diegobethancourth.github.io/multiclass_linear_discrimination_tool/

Everything runs in the browser. Uploaded files never leave your computer.

## What it does

| Topic 8 question | In the lab |
|---|---|
| Q1 · Feature scaling | Standardised vs raw pixels: LDA is unchanged (every prediction identical), logistic regression does not converge on raw pixels. |
| Q2 · Regularization | The inverse penalty C (logistic) and the covariance shrinkage s (LDA), with the Validation and Training path of each. |
| Q3 · Formulations | LDA (Eq. 4), softmax (Eqs. 6–7), one-vs-rest and one-vs-one (pairwise voting), against Naive Bayes, QDA and majority baselines. |
| Q4 · Linear boundaries | The decision map on the two Fisher axes, and the gap between the best linear model and QDA. |
| Q5 · Class errors | Confusion matrix, F1 per variety and the most-confused pairs (SIRA ↔ DERMASON). |

Three views:

- **Control board** (one model at a time): six gauges (macro-F1, grains correct, worst variety, top confused pair, linear vs curved, overfitting gap), the decision map with every Validation grain (click one to see its seven scores), a briefing with the best single move, drifts (a new camera, measurement noise, fewer Training grains, raw pixels, shape-only or size-only features) and a scenario explorer that fits 27 configurations on the same data. The Test set stays locked until you open it once, as in the project, with exact McNemar tests.
- **Compare all models**: the project step by step, Q1 to Q5, then the selection on Validation and the Test set.
- **Virtual camera**: one simulated grain on the dark tray, from the colour image to grayscale, the Otsu threshold, the mask and the 16 features, then classified by the model on the board. Move the camera from 15 cm and watch the same grain change variety.

Every gauge has a **?** with what it measures, how it is calculated and its target. The targets are ours, not the course's.

## Your data

Click **Load data** and choose a CSV (comma or semicolon) or ARFF file with one row per grain, numeric feature columns and one class column. Rows with missing values and exact duplicates are removed, then the data are split 70 / 15 / 15, stratified, with the seed you choose. Any table of numeric features with 2 to 12 classes works; the camera drift and the virtual camera need the 16 Dry Bean features (Koklu & Ozkan, 2020). Results are only comparable to ours if the grains were photographed and measured with the same set-up.

The tool opens with the project's frozen split (`project/data/`). `data/DryBean_13543.csv` is the full de-duplicated file, ready to upload.

## Models

`ml.js` holds plain JavaScript versions of the scikit-learn estimators used in the project: StandardScaler, LDA (lsqr with shrinkage), logistic regression (L-BFGS, L2 penalty, the scikit-learn objective), one-vs-rest and one-vs-one, Gaussian Naive Bayes, QDA (reg 0.1) and a majority baseline. They run in a Web Worker (`worker.js`). On the frozen split they reproduce the project: LDA and Naive Bayes exactly; the selected one-vs-one model reaches Test macro-F1 0.936, as in scikit-learn. At weak penalties (C ≥ 100) the optimiser's stopping point can move a few grains.

## Python

The project's own scripts are in `project/code/` (scikit-learn 1.9). `app/analysis.py` runs the same workflow on any CSV from the command line:

```
pip install -r requirements.txt
python app/analysis.py data/DryBean_13543.csv
```

## Files

```
index.html, app.js      the page
ml.js, worker.js        the models
cvs.js                  the virtual camera (grain image → Otsu → 16 features)
project/                the course package: code, frozen data split, outputs of WS1–WS4
presentation/           slides (HTML and PDF), speaker script, flashcards, study video
report/                 final report (PDF and Word)
data/                   the de-duplicated UCI Dry Bean file
app/analysis.py         the workflow in Python
```

## Team

Team 4 · Abraham Santamaria · Antonio Vallarino · Dang Minh Huynh · Diego Bethancourth
RAS 585 Machine Learning and Artificial Intelligence · Fall 2026 · Instructor: Shenghan Guo, Ph.D. · Arizona State University

## Data

Koklu, M., & Ozkan, I. A. (2020). Multiclass classification of dry beans using computer vision and machine learning techniques. *Computers and Electronics in Agriculture, 174*, 105507. Dataset: UCI Machine Learning Repository, doi:10.24432/C50S4B.
