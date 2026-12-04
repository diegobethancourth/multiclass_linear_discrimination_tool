"""
RAS 585 - Team 4 - WS4 generalizability analysis (Diego Bethancourth)
Topic 8: Multiclass Linear Discrimination, UCI Dry Bean dataset.

Two questions from the guideline's generalizability requirement:

  G1  How much does the WS2 ranking depend on the single Validation split?
      The Training and Validation partitions are pooled (11,511 grains, Test is NOT read)
      and re-split 20 times (stratified 80/20, seeds 0-19). The four frozen WS2
      configurations are refit on each split and scored on its held-out part.

  G2  Does the same workflow carry over to other tabular multiclass problems?
      The workflow is applied unchanged to two datasets that ship with scikit-learn:
      Wine (178 samples, 13 features, 3 classes) and Digits (1,797 samples, 64 features,
      10 classes). Steps: drop exact duplicates, stratified 70/15/15 split (seed 42),
      Pipeline(scaler, model) fit on training only, C chosen on validation by macro-F1,
      one final score on that dataset's test part.

Usage
    python 04_generalizability.py --data-dir 02_Datasets --out-dir outputs/ws4_generalizability
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.datasets import load_digits, load_wine
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsOneClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore', category=ConvergenceWarning)
SEED = 42
FEATURES = ['Area', 'Perimeter', 'MajorAxisLength', 'MinorAxisLength',
            'AspectRation', 'Eccentricity', 'ConvexArea', 'EquivDiameter',
            'Extent', 'Solidity', 'roundness', 'Compactness', 'ShapeFactor1',
            'ShapeFactor2', 'ShapeFactor3', 'ShapeFactor4']


def configs(C_ovo=100.0, C_soft=100.0, shrink=0.6):
    return {
        'Logistic OvO': Pipeline([('scaler', StandardScaler()), ('clf', OneVsOneClassifier(
            LogisticRegression(C=C_ovo, max_iter=2000, random_state=SEED)))]),
        'Logistic multinomial': Pipeline([('scaler', StandardScaler()), ('clf',
            LogisticRegression(C=C_soft, max_iter=2000, random_state=SEED))]),
        'LDA (shrinkage)': Pipeline([('scaler', StandardScaler()), ('clf',
            LinearDiscriminantAnalysis(solver='lsqr', shrinkage=shrink))]),
        'Gaussian NB (baseline)': Pipeline([('scaler', StandardScaler()), ('clf', GaussianNB())]),
    }


def split_sensitivity(data_dir, out):
    pool = pd.concat([pd.read_csv(data_dir / 'DryBean_Train.csv'),
                      pd.read_csv(data_dir / 'DryBean_Validation.csv')], ignore_index=True)
    X, y = pool[FEATURES], pool['Class']
    rows = []
    for seed in range(20):
        Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
        for name, pipe in configs().items():
            p = clone(pipe).fit(Xa, ya).predict(Xb)
            rows.append({'seed': seed, 'model': name, 'macro_f1': f1_score(yb, p, average='macro'),
                         'accuracy': accuracy_score(yb, p)})
    res = pd.DataFrame(rows)
    res.to_csv(out / 'G1_split_sensitivity_runs.csv', index=False)
    res['rank'] = res.groupby('seed').macro_f1.rank(ascending=False)
    summ = res.groupby('model').agg(macro_f1_mean=('macro_f1', 'mean'),
                                    macro_f1_sd=('macro_f1', 'std'),
                                    macro_f1_min=('macro_f1', 'min'),
                                    macro_f1_max=('macro_f1', 'max'),
                                    times_ranked_first=('rank', lambda r: int((r == 1).sum())))
    summ = summ.sort_values('macro_f1_mean', ascending=False).reset_index()
    wide = res.pivot(index='seed', columns='model', values='macro_f1')
    summ['ovo_minus_multinomial_mean'] = (wide['Logistic OvO'] - wide['Logistic multinomial']).mean()
    summ['ovo_beats_multinomial_splits'] = int((wide['Logistic OvO'] > wide['Logistic multinomial']).sum())
    summ['ovo_beats_lda_splits'] = int((wide['Logistic OvO'] > wide['LDA (shrinkage)']).sum())
    summ['ovo_beats_nb_splits'] = int((wide['Logistic OvO'] > wide['Gaussian NB (baseline)']).sum())
    summ.to_csv(out / 'G1_split_sensitivity_summary.csv', index=False)
    print('G1 split sensitivity (20 splits of Train+Validation, Test not read)')
    print(summ.round(4).to_string(index=False))
    return summ


def workflow(name, X, y, out):
    df = pd.DataFrame(X)
    df['y'] = y
    n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    X, y = df.drop(columns='y').to_numpy(), df['y'].to_numpy()
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
    Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.50, stratify=ytmp,
                                          random_state=SEED)
    grid_C = [0.01, 0.1, 1, 10, 100]
    grid_s = [0.0, 0.2, 0.4, 0.6, 0.8]
    rows = []
    for fam in ['Logistic OvO', 'Logistic multinomial', 'LDA (shrinkage)', 'Gaussian NB (baseline)']:
        cand = []
        if fam == 'Logistic OvO':
            cand = [(f'C={c}', configs(C_ovo=c)[fam]) for c in grid_C]
        elif fam == 'Logistic multinomial':
            cand = [(f'C={c}', configs(C_soft=c)[fam]) for c in grid_C]
        elif fam == 'LDA (shrinkage)':
            cand = [(f'shrinkage={s}', configs(shrink=s)[fam]) for s in grid_s]
        else:
            cand = [('-', configs()[fam])]
        best = max(((setting, clone(p).fit(Xtr, ytr)) for setting, p in cand),
                   key=lambda sp: f1_score(yva, sp[1].predict(Xva), average='macro'))
        pva, pte = best[1].predict(Xva), best[1].predict(Xte)
        rows.append({'dataset': name, 'model': fam, 'setting': best[0],
                     'val_macro_f1': f1_score(yva, pva, average='macro'),
                     'test_macro_f1': f1_score(yte, pte, average='macro'),
                     'test_accuracy': accuracy_score(yte, pte)})
    info = {'dataset': name, 'rows_raw': n0, 'duplicates_removed': n0 - len(df),
            'features': X.shape[1], 'classes': int(len(np.unique(y))),
            'train': len(ytr), 'validation': len(yva), 'test': len(yte)}
    return pd.DataFrame(rows), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args()
    data_dir, out = Path(args.data_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    split_sensitivity(data_dir, out)

    tables, infos = [], []
    for name, loader in [('Wine', load_wine), ('Digits', load_digits)]:
        d = loader()
        t, info = workflow(name, d.data, d.target, out)
        tables.append(t)
        infos.append(info)
    res = pd.concat(tables, ignore_index=True)
    res.to_csv(out / 'G2_transfer_results.csv', index=False)
    pd.DataFrame(infos).to_csv(out / 'G2_transfer_datasets.csv', index=False)
    print('\nG2 same workflow on other datasets')
    print(pd.DataFrame(infos).to_string(index=False))
    print(res.round(4).to_string(index=False))
    (out / 'run_record.json').write_text(json.dumps({'seed': SEED, 'dry_bean_test_read': False},
                                                    indent=2))


if __name__ == '__main__':
    main()
