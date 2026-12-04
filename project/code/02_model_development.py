"""
RAS 585 - Team 4 - Workstream 2 (WS2): Model Development
Topic 8: Multiclass Linear Discrimination on the UCI Dry Bean dataset.

Author (WS2): Antonio Vallarino

What this script does
---------------------
Using ONLY the frozen WS1 Training and Validation partitions (raw, unscaled):
  E0  Baselines: majority-class classifier and Gaussian Naive Bayes.
  E1  Feature-scaling study: none / standard / min-max / robust scaling for
      LDA and multinomial logistic regression.
  E2  Multiclass formulations: generative LDA vs. discriminative logistic
      regression (multinomial softmax, one-vs-rest, one-vs-one) vs. linear SVM.
  E3  Regularization: L2 / L1 / elastic-net paths for logistic regression and
      shrinkage path for LDA; collinearity diagnostics (VIF, condition number).
  E4  Model selection on Validation (macro-F1), with 5-fold stratified CV on
      Training as a stability check.
  E5  Linear decision boundaries: 2-D discriminant projection, LDA vs. logistic
      vs. QDA (quadratic reference), and the SIRA-vs-DERMASON hyperplane.
  E6  Class-specific validation errors of the selected model.
  E7  Interpretation: standardized coefficients and LDA discriminant directions.
Finally the selected pipeline is frozen (fit on Training only) and saved for WS3.

Leakage controls
----------------
* Every learned preprocessing step (scaler) lives inside a scikit-learn Pipeline
  that is fit on Training only.
* The Test partition is NEVER read by this script. WS3 applies the frozen
  pipeline to Test once, after this script has finished.

Usage
-----
    python 02_model_development.py --data-dir PATH/TO/02_Datasets --out-dir PATH/TO/ws2_outputs
"""
import argparse
import json
import platform
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from matplotlib.colors import ListedColormap
from sklearn.base import clone
from sklearn.discriminant_analysis import (LinearDiscriminantAnalysis,
                                           QuadraticDiscriminantAnalysis)
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, log_loss,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, MinMaxScaler,
                                   RobustScaler, StandardScaler)
from sklearn.svm import LinearSVC

# ----------------------------------------------------------------------------
# Shared configuration (must match WS1)
# ----------------------------------------------------------------------------
SEED = 42
FEATURES = ['Area', 'Perimeter', 'MajorAxisLength', 'MinorAxisLength',
            'AspectRation', 'Eccentricity', 'ConvexArea', 'EquivDiameter',
            'Extent', 'Solidity', 'roundness', 'Compactness', 'ShapeFactor1',
            'ShapeFactor2', 'ShapeFactor3', 'ShapeFactor4']
TARGET = 'Class'
CLASSES = ['BARBUNYA', 'BOMBAY', 'CALI', 'DERMASON', 'HOROZ', 'SEKER', 'SIRA']
# Fixed categorical colour per class (never re-ordered between figures)
CLASS_COLORS = dict(zip(CLASSES, ['#257de0', '#f47230', '#00b894', '#f2a600',
                                  '#ee7fac', '#008a17', '#6a4ce2']))
C_GRID = np.logspace(-4, 4, 17)          # inverse regularization strength
C_GRID_SMALL = np.logspace(-3, 3, 13)    # for the slower saga / wrapper fits
SELECTION_METRIC = 'val_macro_f1'
LABEL_OFFSETS = {'DERMASON': (1.4, -1.2), 'SEKER': (0.6, -2.0), 'SIRA': (0.6, 0.4), 'BARBUNYA': (-1.6, -1.6), 'CALI': (-1.4, 0.8), 'HOROZ': (-1.4, 1.5)}

plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e6e6e6', 'grid.linewidth': 0.6,
                     'figure.dpi': 110, 'savefig.dpi': 200,
                     'savefig.bbox': 'tight'})


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def load_split(path):
    df = pd.read_csv(path)
    assert list(df.columns) == FEATURES + [TARGET], f'Unexpected columns in {path}'
    assert not df.isna().any().any(), f'Missing values in {path}'
    return df[FEATURES], df[TARGET].to_numpy()


def make_scaler(name):
    return {'none': FunctionTransformer(),            # identity (no scaling)
            'standard': StandardScaler(),
            'minmax': MinMaxScaler(),
            'robust': RobustScaler()}[name]


def logreg(C=1.0, l1_ratio=0.0, class_weight=None, max_iter=2000):
    """Multinomial (softmax) logistic regression. l1_ratio: 0=L2, 1=L1."""
    solver = 'lbfgs' if l1_ratio == 0.0 else 'saga'
    return LogisticRegression(C=C, l1_ratio=l1_ratio, solver=solver,
                              class_weight=class_weight, max_iter=max_iter,
                              tol=1e-4, random_state=SEED)


def evaluate(model, X_tr, y_tr, X_va, y_va):
    """Fit on Training, score on Training and Validation."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always', ConvergenceWarning)
        t0 = time.perf_counter()
        model.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
    converged = not any(issubclass(x.category, ConvergenceWarning) for x in w)
    p_tr, p_va = model.predict(X_tr), model.predict(X_va)
    out = {'train_acc': accuracy_score(y_tr, p_tr),
           'train_macro_f1': f1_score(y_tr, p_tr, average='macro'),
           'val_acc': accuracy_score(y_va, p_va),
           'val_bal_acc': balanced_accuracy_score(y_va, p_va),
           'val_macro_f1': f1_score(y_va, p_va, average='macro'),
           'val_log_loss': np.nan, 'fit_seconds': fit_s,
           'converged': converged}
    if hasattr(model, 'predict_proba'):
        try:
            out['val_log_loss'] = log_loss(y_va, model.predict_proba(X_va),
                                           labels=model.classes_)
        except Exception:
            pass
    return out


def final_estimator(model):
    return model.steps[-1][1] if isinstance(model, Pipeline) else model


def savefig(fig, path):
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main(data_dir, out_dir):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    res_dir, fig_dir, mdl_dir = (out_dir / 'results', out_dir / 'figures',
                                 out_dir / 'model')
    for d in (res_dir, fig_dir, mdl_dir):
        d.mkdir(parents=True, exist_ok=True)

    X_tr, y_tr = load_split(data_dir / 'DryBean_Train.csv')
    X_va, y_va = load_split(data_dir / 'DryBean_Validation.csv')
    assert sorted(np.unique(y_tr)) == CLASSES
    print(f'Train {X_tr.shape}, Validation {X_va.shape}. Test is NOT loaded.')

    T0 = time.perf_counter()
    all_rows = []   # every configuration evaluated (candidate pool)

    def run(experiment, family, formulation, scaler, params, model):
        r = evaluate(model, X_tr, y_tr, X_va, y_va)
        row = {'experiment': experiment, 'family': family,
               'formulation': formulation, 'scaler': scaler,
               'params': json.dumps(params), **r}
        all_rows.append(row)
        return row, model

    # ------------------------------------------------------------------ E0
    print('E0 baselines')
    run('E0_baseline', 'Majority class', 'constant', 'none', {},
        DummyClassifier(strategy='most_frequent'))
    run('E0_baseline', 'Gaussian Naive Bayes', 'generative, diagonal cov.',
        'standard', {}, Pipeline([('scaler', StandardScaler()),
                                  ('clf', GaussianNB())]))

    # ------------------------------------------------------------------ E1
    print('E1 scaling study')
    scaling_rows = []
    for sc in ['none', 'standard', 'minmax', 'robust']:
        r, _ = run('E1_scaling', 'LDA', 'generative, shared cov.', sc, {},
                   Pipeline([('scaler', make_scaler(sc)),
                             ('clf', LinearDiscriminantAnalysis())]))
        scaling_rows.append({**r, 'model': 'LDA', 'setting': 'default'})
        r, m = run('E1_scaling', 'Logistic regression', 'multinomial', sc,
                   {'C': 1.0, 'penalty': 'L2'},
                   Pipeline([('scaler', make_scaler(sc)),
                             ('clf', logreg(C=1.0, max_iter=1000))]))
        scaling_rows.append({**r, 'model': 'LogReg (C=1)', 'setting': 'C=1',
                             'n_iter': int(np.max(final_estimator(m).n_iter_))})
        # tuned C for each scaler, so the comparison is fair
        best = None
        for C in C_GRID:
            m = Pipeline([('scaler', make_scaler(sc)),
                          ('clf', logreg(C=C, max_iter=1000))])
            r = evaluate(m, X_tr, y_tr, X_va, y_va)
            r['n_iter'] = int(np.max(final_estimator(m).n_iter_))
            r['C'] = C
            if best is None or r['val_macro_f1'] > best['val_macro_f1']:
                best = r
        scaling_rows.append({**best, 'model': 'LogReg (tuned C)',
                             'setting': f"C={best['C']:.3g}", 'scaler': sc})
    df_scaling = pd.DataFrame(scaling_rows)[
        ['model', 'scaler', 'setting', 'val_acc', 'val_macro_f1',
         'train_acc', 'converged', 'n_iter', 'fit_seconds']]
    df_scaling.to_csv(res_dir / 'E1_scaling_study.csv', index=False)

    # LDA scale invariance check: are predictions identical across scalers?
    lda_preds = {sc: Pipeline([('scaler', make_scaler(sc)),
                               ('clf', LinearDiscriminantAnalysis())])
                 .fit(X_tr, y_tr).predict(X_va)
                 for sc in ['none', 'standard', 'minmax', 'robust']}
    lda_invariance = {sc: float(np.mean(lda_preds[sc] == lda_preds['standard']))
                      for sc in lda_preds}

    # Feature magnitude figure (why scaling matters)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    sd = X_tr.std().sort_values()
    ax.barh(sd.index, sd.values, color='#257de0', height=0.6)
    ax.set_xscale('log')
    ax.set_xlabel('Training standard deviation (log scale)')
    ax.set_title('Raw feature scales differ by a factor of about 5 × 10^7')
    ax.grid(axis='y', visible=False)
    savefig(fig, fig_dir / 'E1_feature_scales.png')

    # ------------------------------------------------------------------ E3
    # (run before E2 so the selected C for each formulation is grid-tuned)
    print(f'  [{time.perf_counter()-T0:.0f}s]'); print('E3 regularization paths')
    path_rows = []
    for C in C_GRID:
        m = Pipeline([('scaler', StandardScaler()), ('clf', logreg(C=C))])
        r = evaluate(m, X_tr, y_tr, X_va, y_va)
        coef = final_estimator(m).coef_
        path_rows.append({'penalty': 'L2', 'C': C, **r,
                          'coef_l2_norm': float(np.linalg.norm(coef)),
                          'n_active_features': int(np.sum(np.any(np.abs(coef) > 1e-8, axis=0)))})
        all_rows.append({'experiment': 'E3_regularization',
                         'family': 'Logistic regression',
                         'formulation': 'multinomial', 'scaler': 'standard',
                         'params': json.dumps({'C': C, 'penalty': 'L2'}), **r})
    for l1r, name in [(1.0, 'L1'), (0.5, 'ElasticNet(0.5)')]:
        for C in C_GRID_SMALL:
            m = Pipeline([('scaler', StandardScaler()),
                          ('clf', logreg(C=C, l1_ratio=l1r, max_iter=3000))])
            r = evaluate(m, X_tr, y_tr, X_va, y_va)
            coef = final_estimator(m).coef_
            path_rows.append({'penalty': name, 'C': C, **r,
                              'coef_l2_norm': float(np.linalg.norm(coef)),
                              'n_active_features': int(np.sum(np.any(np.abs(coef) > 1e-8, axis=0)))})
            all_rows.append({'experiment': 'E3_regularization',
                             'family': 'Logistic regression',
                             'formulation': 'multinomial', 'scaler': 'standard',
                             'params': json.dumps({'C': C, 'penalty': name}), **r})
    df_path = pd.DataFrame(path_rows)
    df_path.to_csv(res_dir / 'E3_logreg_regularization_path.csv', index=False)

    # class weighting (imbalance) for L2 logistic regression
    for C in C_GRID:
        m = Pipeline([('scaler', StandardScaler()),
                      ('clf', logreg(C=C, class_weight='balanced'))])
        run('E3_regularization', 'Logistic regression', 'multinomial',
            'standard', {'C': C, 'penalty': 'L2', 'class_weight': 'balanced'}, m)

    # LDA shrinkage path
    lda_rows = []
    for s in list(np.round(np.linspace(0, 1, 21), 2)) + ['auto']:
        m = Pipeline([('scaler', StandardScaler()),
                      ('clf', LinearDiscriminantAnalysis(solver='lsqr', shrinkage=s))])
        r, _ = run('E3_regularization', 'LDA', 'generative, shared cov.',
                   'standard', {'solver': 'lsqr', 'shrinkage': s}, m)
        lda_rows.append({'shrinkage': s, **r})
    for priors_name, priors in [('uniform', np.full(7, 1 / 7))]:
        run('E3_regularization', 'LDA', 'generative, shared cov.', 'standard',
            {'solver': 'svd', 'priors': priors_name},
            Pipeline([('scaler', StandardScaler()),
                      ('clf', LinearDiscriminantAnalysis(priors=priors))]))
    df_lda = pd.DataFrame(lda_rows)
    df_lda.to_csv(res_dir / 'E3_lda_shrinkage_path.csv', index=False)
    auto_lw = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')
    auto_lw.fit(StandardScaler().fit_transform(X_tr), y_tr)

    # Collinearity diagnostics (Training only)
    Z = StandardScaler().fit_transform(X_tr)
    corr = np.corrcoef(Z, rowvar=False)
    vif = np.diag(np.linalg.pinv(corr))
    eig = np.linalg.eigvalsh(corr)
    df_vif = pd.DataFrame({'feature': FEATURES, 'VIF': vif}).sort_values('VIF', ascending=False)
    df_vif.to_csv(res_dir / 'E3_vif_training.csv', index=False)
    collinearity = {'condition_number_corr_matrix': float(eig.max() / eig.min()),
                    'smallest_eigenvalue': float(eig.min()),
                    'n_features_VIF_gt_10': int(np.sum(vif > 10))}

    # Figure: regularization paths
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    styles = {'L2': ('#257de0', 'o'), 'L1': ('#f47230', 's'),
              'ElasticNet(0.5)': ('#00b894', '^')}
    for pen, (col, mk) in styles.items():
        d = df_path[df_path.penalty == pen]
        axes[0].plot(d.C, d.val_macro_f1, color=col, marker=mk, ms=4, lw=1.8, label=f'{pen} (validation)')
        if pen == 'L2':
            axes[0].plot(d.C, d.train_macro_f1, color=col, ls='--', lw=1.2, label='L2 (training)')
        axes[1].plot(d.C, d.n_active_features, color=col, marker=mk, ms=4, lw=1.8, label=pen)
        axes[2].plot(d.C, d.coef_l2_norm, color=col, marker=mk, ms=4, lw=1.8, label=pen)
    axes[0].set(xscale='log', xlabel='C  (weaker regularization  →)', ylabel='Macro-F1',
                title='(a) Accuracy vs. regularization', ylim=(0.5, 0.97))
    axes[1].set(xscale='log', xlabel='C', ylabel='Features with non-zero weight',
                title='(b) Sparsity (L1 removes features)', ylim=(0, 17))
    axes[2].set(xscale='log', yscale='log', xlabel='C', ylabel='‖W‖ (Frobenius)',
                title='(c) Coefficient size grows as penalty weakens')
    for a in axes:
        a.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    savefig(fig, fig_dir / 'E3_logreg_regularization_paths.png')

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    d = df_lda[df_lda.shrinkage != 'auto']
    ax.plot(d.shrinkage.astype(float), d.val_macro_f1, color='#257de0', marker='o', ms=4, lw=1.8, label='Validation')
    ax.plot(d.shrinkage.astype(float), d.train_macro_f1, color='#257de0', ls='--', lw=1.2, label='Training')
    a_f1 = float(df_lda.loc[df_lda.shrinkage == 'auto', 'val_macro_f1'].iloc[0])
    ax.axhline(a_f1, color='#666666', ls=':', lw=1.2, label=f'Ledoit-Wolf auto ({a_f1:.3f})')
    ax.set(xlabel='Shrinkage λ  (0 = pooled covariance, 1 = diagonal)', ylabel='Macro-F1',
           title='LDA covariance shrinkage path')
    ax.legend(frameon=False, fontsize=8)
    savefig(fig, fig_dir / 'E3_lda_shrinkage_path.png')

    # ------------------------------------------------------------------ E2
    print(f'  [{time.perf_counter()-T0:.0f}s]'); print('E2 multiclass formulations')
    form_rows = []
    best_lda = df_lda.sort_values(['val_macro_f1', 'val_acc'], ascending=False).iloc[0]
    form_rows.append({'formulation': 'LDA (generative, shared covariance)',
                      'n_binary_models': 'one joint model',
                      'best_setting': f"shrinkage={best_lda.shrinkage}",
                      **{k: best_lda[k] for k in ['val_acc', 'val_macro_f1', 'val_bal_acc', 'train_acc', 'fit_seconds']}})
    form_specs = [
        ('Logistic regression, multinomial (softmax)', 'one joint model',
         lambda C: logreg(C=C)),
        ('Logistic regression, one-vs-rest (OvR)', '7 binary models',
         lambda C: OneVsRestClassifier(logreg(C=C))),
        ('Logistic regression, one-vs-one (OvO)', '21 binary models',
         lambda C: OneVsOneClassifier(logreg(C=C))),
        ('Linear SVM, one-vs-rest (hinge loss)', '7 binary models',
         lambda C: LinearSVC(C=C, dual=False, max_iter=5000, random_state=SEED)),
    ]
    for name, nmod, factory in form_specs:
        best = None
        for C in C_GRID_SMALL:
            r, _ = run('E2_formulation', name.split(',')[0], name, 'standard',
                       {'C': C}, Pipeline([('scaler', StandardScaler()),
                                           ('clf', factory(C))]))
            if best is None or r['val_macro_f1'] > best['val_macro_f1']:
                best = {**r, 'C': C}
        form_rows.append({'formulation': name, 'n_binary_models': nmod,
                          'best_setting': f"C={best['C']:.3g}",
                          **{k: best[k] for k in ['val_acc', 'val_macro_f1', 'val_bal_acc', 'train_acc', 'fit_seconds']}})
    # Non-linear reference (not a candidate for selection: not a linear model)
    # Unregularized QDA fails: per-class covariance matrices are rank-deficient
    # (a direct symptom of the near-duplicate features), so reg_param is tuned.
    rq, qda_reg = None, None
    for rp in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]:
        try:
            r = evaluate(Pipeline([('scaler', StandardScaler()),
                                   ('clf', QuadraticDiscriminantAnalysis(reg_param=rp))]),
                         X_tr, y_tr, X_va, y_va)
        except np.linalg.LinAlgError:
            continue
        if rq is None or r['val_macro_f1'] > rq['val_macro_f1']:
            rq, qda_reg = r, rp
    form_rows.append({'formulation': 'QDA (quadratic reference, NOT linear)',
                      'n_binary_models': 'one joint model', 'best_setting': f'reg_param={qda_reg:g}',
                      **{k: rq[k] for k in ['val_acc', 'val_macro_f1', 'val_bal_acc', 'train_acc', 'fit_seconds']}})
    df_form = pd.DataFrame(form_rows)
    df_form.to_csv(res_dir / 'E2_multiclass_formulations.csv', index=False)

    # ------------------------------------------------------------------ E4
    print(f'  [{time.perf_counter()-T0:.0f}s]'); print('E4 model selection')
    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(res_dir / 'E4_all_configurations_validation.csv', index=False)
    linear = df_all[~df_all.experiment.eq('E0_baseline')].copy()
    linear = linear[linear.converged]
    linear = linear.sort_values([SELECTION_METRIC, 'val_acc'], ascending=False)

    def build(row):
        p = json.loads(row['params'])
        sc = make_scaler(row['scaler'])
        if row['family'] == 'LDA':
            if p.get('solver') == 'lsqr':
                clf = LinearDiscriminantAnalysis(solver='lsqr', shrinkage=p['shrinkage'])
            elif p.get('priors') == 'uniform':
                clf = LinearDiscriminantAnalysis(priors=np.full(7, 1 / 7))
            else:
                clf = LinearDiscriminantAnalysis()
        elif row['family'] == 'Linear SVM':
            clf = LinearSVC(C=p['C'], dual=False, max_iter=5000, random_state=SEED)
        else:
            l1r = {'L2': 0.0, 'L1': 1.0, 'ElasticNet(0.5)': 0.5}.get(p.get('penalty', 'L2'), 0.0)
            base = logreg(C=p['C'], l1_ratio=l1r, class_weight=p.get('class_weight'),
                          max_iter=3000 if l1r > 0 else 2000)
            if 'one-vs-rest' in row['formulation']:
                clf = OneVsRestClassifier(base)
            elif 'one-vs-one' in row['formulation']:
                clf = OneVsOneClassifier(base)
            else:
                clf = base
        return Pipeline([('scaler', sc), ('clf', clf)])

    # Stability check: 5-fold stratified CV on Training for the top candidate
    # of each model family/formulation (CV never touches Validation or Test).
    top = (linear.groupby('formulation', sort=False).head(1)).head(8)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_rows = []
    for _, row in top.iterrows():
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', ConvergenceWarning)
            cv = cross_validate(build(row), X_tr, y_tr, cv=skf,
                                scoring=['accuracy', 'f1_macro'], n_jobs=2)
        cv_rows.append({'formulation': row['formulation'], 'scaler': row['scaler'],
                        'params': row['params'],
                        'val_macro_f1': row['val_macro_f1'], 'val_acc': row['val_acc'],
                        'cv5_macro_f1_mean': cv['test_f1_macro'].mean(),
                        'cv5_macro_f1_std': cv['test_f1_macro'].std(),
                        'cv5_acc_mean': cv['test_accuracy'].mean(),
                        'cv5_acc_std': cv['test_accuracy'].std()})
    df_cv = pd.DataFrame(cv_rows)
    df_cv.to_csv(res_dir / 'E4_top_candidates_cv.csv', index=False)

    sel_row = linear.iloc[0]
    selected = build(sel_row).fit(X_tr, y_tr)
    print('Selected:', sel_row['formulation'], sel_row['params'],
          f"val macro-F1={sel_row['val_macro_f1']:.4f}")
    # best LDA also frozen as the main generative alternative
    lda_row = linear[linear.family == 'LDA'].iloc[0]
    lda_best = build(lda_row).fit(X_tr, y_tr)
    # best converged multinomial (softmax) L2 logistic regression: the
    # interpretable runner-up (one coefficient matrix + calibrated probabilities)
    mn_row = linear[(linear.family == 'Logistic regression') &
                    (linear.formulation == 'multinomial') &
                    (~linear.params.str.contains('L1|Elastic|balanced'))].iloc[0]
    multinomial = build(mn_row).fit(X_tr, y_tr)

    # McNemar test (exact, two-sided) on Validation: selected vs. alternatives
    from scipy.stats import binomtest
    def mcnemar(pa, pb):
        a_ok, b_ok = pa == y_va, pb == y_va
        n01, n10 = int(np.sum(a_ok & ~b_ok)), int(np.sum(~a_ok & b_ok))
        pval = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
        return n01, n10, pval
    mc_rows = []
    gnb_tmp = Pipeline([('scaler', StandardScaler()), ('clf', GaussianNB())]).fit(X_tr, y_tr)
    for name, mdl in [('Multinomial logistic (runner-up)', multinomial),
                      ('Best LDA', lda_best), ('Gaussian NB baseline', gnb_tmp)]:
        n01, n10, pv = mcnemar(selected.predict(X_va), mdl.predict(X_va))
        mc_rows.append({'comparison': f'Selected vs {name}', 'selected_right_other_wrong': n01,
                        'selected_wrong_other_right': n10, 'exact_mcnemar_p': pv})
    pd.DataFrame(mc_rows).to_csv(res_dir / 'E4_mcnemar_validation.csv', index=False)

    # ------------------------------------------------------------------ E6
    print('E6 class-specific validation errors')
    pred_sel = selected.predict(X_va)
    pred_lda = lda_best.predict(X_va)
    gnb = Pipeline([('scaler', StandardScaler()), ('clf', GaussianNB())]).fit(X_tr, y_tr)
    pred_gnb = gnb.predict(X_va)
    per_class = []
    for name, pred in [('Selected', pred_sel), ('Best LDA', pred_lda), ('Gaussian NB baseline', pred_gnb)]:
        p, r, f, s = precision_recall_fscore_support(y_va, pred, labels=CLASSES, zero_division=0)
        for c, pi, ri, fi, si in zip(CLASSES, p, r, f, s):
            per_class.append({'model': name, 'class': c, 'precision': pi,
                              'recall': ri, 'f1': fi, 'support': int(si)})
    df_pc = pd.DataFrame(per_class)
    df_pc.to_csv(res_dir / 'E6_per_class_validation.csv', index=False)

    cm = confusion_matrix(y_va, pred_sel, labels=CLASSES)
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(res_dir / 'E6_confusion_matrix_validation_selected.csv')
    pairs = []
    for i, a in enumerate(CLASSES):
        for j, b in enumerate(CLASSES):
            if i != j and cm[i, j] > 0:
                pairs.append({'true': a, 'predicted': b, 'count': int(cm[i, j]),
                              'share_of_true_class': cm[i, j] / cm[i].sum()})
    df_pairs = pd.DataFrame(pairs).sort_values('count', ascending=False)
    df_pairs.to_csv(res_dir / 'E6_confused_pairs_validation.csv', index=False)

    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    im = ax.imshow(cmn, cmap='Blues', vmin=0, vmax=1)
    ax.grid(False)
    for i in range(7):
        for j in range(7):
            if cm[i, j] > 0:
                ax.text(j, i, f'{cm[i, j]}\n{cmn[i, j]:.0%}', ha='center', va='center',
                        fontsize=7.5, color='white' if cmn[i, j] > 0.55 else '#191919')
    ax.set_xticks(range(7), CLASSES, rotation=45, ha='right')
    ax.set_yticks(range(7), CLASSES)
    ax.set(xlabel='Predicted class', ylabel='True class',
           title='Validation confusion matrix (selected model)\ncount and row-normalized recall')
    fig.colorbar(im, ax=ax, fraction=0.046, label='Share of true class')
    savefig(fig, fig_dir / 'E6_confusion_matrix_validation.png')

    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.26
    x = np.arange(7)
    for k, (name, col) in enumerate([('Gaussian NB baseline', '#9c9c9c'),
                                     ('Best LDA', '#f47230'), ('Selected', '#257de0')]):
        d = df_pc[df_pc.model == name].set_index('class').loc[CLASSES]
        ax.bar(x + (k - 1) * w, d.f1, width=w - 0.03, color=col, label=name)
    ax.set_xticks(x, CLASSES)
    ax.set(ylim=(0.6, 1.01), ylabel='Validation F1', title='Per-class F1 on Validation')
    ax.grid(axis='x', visible=False)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc='lower left')
    savefig(fig, fig_dir / 'E6_per_class_f1.png')

    # ------------------------------------------------------------------ E5
    print('E5 linear decision boundaries')
    scaler2 = StandardScaler().fit(X_tr)
    Ztr, Zva = scaler2.transform(X_tr), scaler2.transform(X_va)
    proj = LinearDiscriminantAnalysis(n_components=2).fit(Ztr, y_tr)
    Ptr, Pva = proj.transform(Ztr), proj.transform(Zva)
    evr = proj.explained_variance_ratio_
    models2d = {'LDA (linear)': LinearDiscriminantAnalysis(),
                'Multinomial logistic (linear)': LogisticRegression(C=float(json.loads(sel_row['params']).get('C', 1.0)) if sel_row['family'] == 'Logistic regression' else 1.0, max_iter=2000),
                'QDA (quadratic reference)': QuadraticDiscriminantAnalysis(reg_param=1e-4)}
    xx, yy = np.meshgrid(np.linspace(Ptr[:, 0].min() - 1, Ptr[:, 0].max() + 1, 500),
                         np.linspace(Ptr[:, 1].min() - 1, Ptr[:, 1].max() + 1, 500))
    cmap = ListedColormap([CLASS_COLORS[c] for c in CLASSES])
    cidx = {c: i for i, c in enumerate(CLASSES)}
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    acc2d = {}
    for ax, (name, m) in zip(axes, models2d.items()):
        m.fit(Ptr, y_tr)
        acc2d[name] = accuracy_score(y_va, m.predict(Pva))
        Zg = np.vectorize(cidx.get)(m.predict(np.c_[xx.ravel(), yy.ravel()])).reshape(xx.shape)
        ax.contourf(xx, yy, Zg, levels=np.arange(-0.5, 7.5, 1), cmap=cmap, alpha=0.18)
        ax.contour(xx, yy, Zg, levels=np.arange(-0.5, 7.5, 1), colors='#444444', linewidths=0.6)
        for c in CLASSES:
            msk = y_va == c
            ax.scatter(Pva[msk, 0], Pva[msk, 1], s=7, color=CLASS_COLORS[c], alpha=0.75,
                       edgecolors='white', linewidths=0.2, label=c)
            if c == 'BOMBAY':
                continue
            cx, cy = np.median(Pva[msk], axis=0) + np.array(LABEL_OFFSETS.get(c, (0, 0)))
            ax.annotate(c, (cx, cy), fontsize=8, weight='bold', ha='center', color='#191919',
                        bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85))
        ax.annotate('BOMBAY lies off-plot at LD1 ≈ −20\n(perfectly separated)', xy=(-9.8, -5.2),
                    fontsize=7.5, color='#191919', ha='left',
                    bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='#cccccc', alpha=0.9))
        ax.set_xlim(-10, 5); ax.set_ylim(-6, 9)
        ax.set(title=f'{name}\nvalidation accuracy in 2-D: {acc2d[name]:.3f}',
               xlabel=f'LD1 ({evr[0]:.0%} of between-class variance)')
        ax.grid(False)
    axes[0].set_ylabel(f'LD2 ({evr[1]:.0%} of between-class variance)')
    fig.suptitle('Decision regions in the first two discriminant directions (fit on Training, points = Validation)', y=1.01)
    fig.tight_layout()
    savefig(fig, fig_dir / 'E5_decision_boundaries_LD_space.png')

    # SIRA vs DERMASON pairwise hyperplane of the selected model
    sel_clf = final_estimator(selected)
    sel_classes = list(final_estimator(multinomial).classes_)
    dfun = multinomial.decision_function(X_va)   # softmax logits: f_k(x) = w_k.x + b_k
    i_s, i_d = sel_classes.index('SIRA'), sel_classes.index('DERMASON')
    margin = dfun[:, i_s] - dfun[:, i_d]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.linspace(-40, 40, 81)
    for c in ['DERMASON', 'SIRA']:
        ax.hist(np.clip(margin[y_va == c], -40, 40), bins=bins, alpha=0.55,
                color=CLASS_COLORS[c], label=f'True {c} (n={np.sum(y_va == c)})')
    ax.axvline(0, color='#191919', lw=1.2)
    ax.text(0.3, ax.get_ylim()[1] * 0.92, 'hyperplane\nf_SIRA = f_DERMASON', fontsize=8)
    ax.set(xlabel='Logit difference  f_SIRA(x) − f_DERMASON(x)  of the multinomial model (clipped at ±40)',
           ylabel='Validation beans', title='Overlap across the SIRA–DERMASON linear boundary')
    pd.DataFrame({'class': y_va, 'sira_minus_dermason_logit': margin}).query("`class` in ['SIRA','DERMASON']").to_csv(res_dir / 'E5_sira_dermason_margin.csv', index=False)
    ax.legend(frameon=False, fontsize=8)
    savefig(fig, fig_dir / 'E5_sira_dermason_margin.png')

    # ------------------------------------------------------------------ E7
    print('E7 interpretation')
    mn_clf = final_estimator(multinomial)
    if True:
        coef = pd.DataFrame(mn_clf.coef_, index=mn_clf.classes_, columns=FEATURES)
        coef.to_csv(res_dir / 'E7_multinomial_coefficients.csv')
        strong_m = Pipeline([('scaler', StandardScaler()), ('clf', logreg(C=0.1))]).fit(X_tr, y_tr)
        coef_s = pd.DataFrame(final_estimator(strong_m).coef_, index=CLASSES, columns=FEATURES)
        coef_s.to_csv(res_dir / 'E7_multinomial_coefficients_C0.1.csv')
        fig, axes = plt.subplots(2, 1, figsize=(11, 7.6), sharex=True)
        for ax, (ttl, cf) in zip(axes, [(f'(a) Strong penalty, C = 0.1  (validation macro-F1 {df_path[(df_path.penalty=="L2") & np.isclose(df_path.C, 0.1)].val_macro_f1.iloc[0]:.3f})', coef_s),
                                        (f'(b) Weak penalty, C = {mn_clf.C:g}  (validation macro-F1 {mn_row.val_macro_f1:.3f})', coef)]):
            lim = np.abs(cf.values).max()
            im = ax.imshow(cf.values, cmap='RdBu_r', vmin=-lim, vmax=lim, aspect='auto')
            ax.grid(False)
            ax.set_yticks(range(7), cf.index)
            ax.set_title(ttl, fontsize=10, loc='left')
            fig.colorbar(im, ax=ax, fraction=0.025, label='Weight per 1 SD')
        axes[1].set_xticks(range(16), FEATURES, rotation=50, ha='right')
        fig.suptitle('Multinomial logistic regression: standardized class weights (red raises the class score)', y=0.995)
        fig.tight_layout()
        savefig(fig, fig_dir / 'E7_multinomial_coefficients.png')

    # Coefficient instability under collinearity: weak vs selected penalty
    weak = Pipeline([('scaler', StandardScaler()), ('clf', logreg(C=1e4, max_iter=5000))]).fit(X_tr, y_tr)
    strong = Pipeline([('scaler', StandardScaler()), ('clf', logreg(C=0.1))]).fit(X_tr, y_tr)
    inst = pd.DataFrame({
        'feature': FEATURES,
        'BOMBAY_weight_C=1e4': final_estimator(weak).coef_[1],
        'BOMBAY_weight_C=0.1': final_estimator(strong).coef_[1],
    })
    inst.to_csv(res_dir / 'E7_coefficient_instability_BOMBAY.csv', index=False)

    lda_scal = pd.DataFrame(proj.scalings_[:, :2], index=FEATURES, columns=['LD1', 'LD2'])
    lda_scal['LD1_abs'] = lda_scal.LD1.abs()
    lda_scal.sort_values('LD1_abs', ascending=False).drop(columns='LD1_abs').to_csv(res_dir / 'E7_lda_discriminant_directions.csv')

    # ------------------------------------------------------------------ Freeze
    print('Freezing selected pipeline for WS3')
    joblib.dump(selected, mdl_dir / 'ws2_selected_pipeline.joblib')
    joblib.dump(lda_best, mdl_dir / 'ws2_best_lda_pipeline.joblib')
    joblib.dump(multinomial, mdl_dir / 'ws2_multinomial_logreg_pipeline.joblib')
    joblib.dump(gnb, mdl_dir / 'ws2_baseline_gaussian_nb_pipeline.joblib')

    # Features kept by the sparse L1 model at C = 0.1 (strong penalty)
    l1 = Pipeline([('scaler', StandardScaler()), ('clf', logreg(C=0.1, l1_ratio=1.0, max_iter=5000))]).fit(X_tr, y_tr)
    active = np.any(np.abs(final_estimator(l1).coef_) > 1e-8, axis=0)
    l1_info = {'C': 0.1, 'kept': [f for f, a in zip(FEATURES, active) if a],
               'dropped': [f for f, a in zip(FEATURES, active) if not a],
               'val_macro_f1': float(f1_score(y_va, l1.predict(X_va), average='macro'))}

    # Summary figures: formulations (with CV error bars) and scaling
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    d = df_form.copy()
    short = ['LDA', 'LogReg\nmultinomial', 'LogReg\nOvR', 'LogReg\nOvO', 'Linear SVM\nOvR', 'QDA\n(non-linear ref.)']
    cols = ['#f47230', '#257de0', '#257de0', '#257de0', '#00b894', '#9c9c9c']
    ax.bar(range(len(d)), d.val_macro_f1, color=cols, width=0.6)
    for i, v in enumerate(d.val_macro_f1):
        ax.text(i, v + 0.001, f'{v:.3f}', ha='center', fontsize=8)
    b = df_all[df_all.experiment == 'E0_baseline'].set_index('family')
    ax.axhline(b.loc['Gaussian Naive Bayes', 'val_macro_f1'], color='#191919', ls='--', lw=1)
    ax.text(len(d) - 0.5, b.loc['Gaussian Naive Bayes', 'val_macro_f1'] + 0.001, 'Gaussian NB baseline', ha='right', fontsize=8)
    ax.set_xticks(range(len(d)), short, fontsize=8)
    ax.set(ylim=(0.89, 0.945), ylabel='Validation macro-F1', title='Multiclass formulations (each with tuned regularization)')
    ax.grid(axis='x', visible=False)
    savefig(fig, fig_dir / 'E2_formulations.png')

    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    d = df_scaling
    x = np.arange(4)
    for k, (mname, col) in enumerate([('LDA', '#f47230'), ('LogReg (C=1)', '#9fc5f0'), ('LogReg (tuned C)', '#257de0')]):
        dd = d[d.model == mname].set_index('scaler').loc[['none', 'standard', 'minmax', 'robust']]
        ax.bar(x + (k - 1) * 0.26, dd.val_macro_f1, width=0.23, color=col, label=mname)
        for xi, (v, conv) in enumerate(zip(dd.val_macro_f1, dd.converged)):
            ax.text(xi + (k - 1) * 0.26, v + 0.003, f'{v:.3f}' + ('' if conv else '*'), ha='center', fontsize=7)
    ax.set_xticks(x, ['No scaling', 'Standard', 'Min-max', 'Robust'])
    ax.set(ylim=(0.8, 0.96), ylabel='Validation macro-F1', title='Effect of feature scaling (* = solver did not converge)')
    ax.grid(axis='x', visible=False)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc='upper left')
    savefig(fig, fig_dir / 'E1_scaling_effect.png')
    pd.DataFrame({'y_true': y_va, 'y_pred_selected': pred_sel,
                  'y_pred_best_lda': pred_lda, 'y_pred_gnb_baseline': pred_gnb}
                 ).to_csv(res_dir / 'validation_predictions.csv', index=False)

    baselines = df_all[df_all.experiment == 'E0_baseline'][['family', 'val_acc', 'val_macro_f1', 'val_bal_acc', 'train_acc']]
    baselines.to_csv(res_dir / 'E0_baselines.csv', index=False)

    card = {
        'status': 'FROZEN by WS2 - do not refit; evaluate once on Test (WS3)',
        'selected_model': {'formulation': sel_row['formulation'], 'scaler': sel_row['scaler'],
                           'params': json.loads(sel_row['params']),
                           'pipeline_repr': repr(selected)},
        'selection_rule': 'Highest Validation macro-F1 among converged linear candidates; ties broken by Validation accuracy.',
        'validation_metrics': {k: float(sel_row[k]) for k in ['val_acc', 'val_macro_f1', 'val_bal_acc', 'val_log_loss', 'train_acc']},
        'best_lda_alternative': {'params': json.loads(lda_row['params']),
                                 'val_acc': float(lda_row['val_acc']), 'val_macro_f1': float(lda_row['val_macro_f1'])},
        'fit_data': 'DryBean_Train.csv only (9,480 rows); Test never loaded by WS2',
        'n_configurations_evaluated': int(len(df_all)),
        'multinomial_runner_up': {'params': json.loads(mn_row['params']), 'val_acc': float(mn_row['val_acc']),
                                  'val_macro_f1': float(mn_row['val_macro_f1'])},
        'l1_sparse_model': l1_info,
        'mcnemar_validation': mc_rows,
        'frozen_files': {'primary (selected)': 'ws2_selected_pipeline.joblib',
                         'interpretable runner-up': 'ws2_multinomial_logreg_pipeline.joblib',
                         'generative alternative': 'ws2_best_lda_pipeline.joblib',
                         'baseline': 'ws2_baseline_gaussian_nb_pipeline.joblib'},
        'lda_scale_invariance_agreement_with_standard': lda_invariance,
        'collinearity_training': collinearity,
        'two_d_projection': {'explained_between_class_variance_LD1_LD2': [float(e) for e in evr],
                             'val_accuracy_2d': acc2d},
        'environment': {'python': platform.python_version(), 'scikit-learn': sklearn.__version__,
                        'pandas': pd.__version__, 'numpy': np.__version__},
        'how_to_use_ws3': "pipe = joblib.load('ws2_selected_pipeline.joblib'); y_hat = pipe.predict(test[FEATURES])  # raw, unscaled Test features",
    }
    (mdl_dir / 'model_card.json').write_text(json.dumps(card, indent=2, default=str), encoding='utf-8')
    print(json.dumps(card['selected_model']['params']), card['validation_metrics'])
    print('Done. Test partition untouched.')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', required=True, help='Folder with DryBean_Train.csv and DryBean_Validation.csv')
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()
    main(a.data_dir, a.out_dir)
