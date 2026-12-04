"""
RAS 585 - Team 4 - WS4 figures for the report and the slides (Diego Bethancourth)

Redraws the key WS1/WS2/WS3/WS4 results in one style (ASU maroon/gold, Arial) from the CSVs
the other scripts already wrote. Nothing is recomputed here; no model is loaded and the Test
file is not read (the WS3 figures come from WS3's result CSVs).

Usage
    python 05_ws4_figures.py --ws1-eda 04_EDA --ws2-results outputs/results \
        --ws3-results outputs/ws3/results --ws4-results outputs/ws4_generalizability \
        --out-dir outputs/ws4_figures
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MAROON, GOLD, INK, GREY, LIGHT = '#8C1D40', '#E0A100', '#191919', '#7D8792', '#C9CDD2'
plt.rcParams.update({'font.family': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
                     'font.size': 10.5, 'axes.edgecolor': '#9aa0a6', 'axes.linewidth': 0.8,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 11.5, 'axes.titleweight': 'bold',
                     'xtick.color': '#444', 'ytick.color': '#444', 'savefig.dpi': 220})


def bar_end_round(ax):
    for p in ax.patches:
        p.set_linewidth(0)


def class_distribution(eda, out):
    d = pd.read_csv(eda / 'class_distribution.csv').sort_values('deduplicated')
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.barh(d.Class, d.deduplicated, color=MAROON, height=0.62)
    tot = d.deduplicated.sum()
    for y, v in enumerate(d.deduplicated):
        ax.text(v + 40, y, f'{v:,}  ({v / tot:.1%})', va='center', fontsize=9.5, color=INK)
    ax.set_xlim(0, d.deduplicated.max() * 1.28)
    ax.set_xlabel('grains after de-duplication (n = 13,543)')
    ax.grid(axis='x', color='#eeeeee')
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / 'W1_class_distribution.png')
    plt.close(fig)


def formulations(res, out):
    f = pd.read_csv(res / 'E2_multiclass_formulations.csv')
    cv = pd.read_csv(res / 'E4_top_candidates_cv.csv')
    short = {'LDA (generative, shared covariance)': 'LDA\n(shrinkage 0.6)',
             'Logistic regression, multinomial (softmax)': 'Logistic\nmultinomial',
             'Logistic regression, one-vs-rest (OvR)': 'Logistic\none-vs-rest',
             'Logistic regression, one-vs-one (OvO)': 'Logistic\none-vs-one',
             'Linear SVM, one-vs-rest (hinge loss)': 'Linear SVM\none-vs-rest',
             'QDA (quadratic reference, NOT linear)': 'QDA\n(non-linear ref.)'}
    cvmap = {'Logistic regression, one-vs-one (OvO)': 0, 'Logistic regression, multinomial (softmax)': 2,
             'Logistic regression, one-vs-rest (OvR)': 3, 'Linear SVM, one-vs-rest (hinge loss)': 4,
             'LDA (generative, shared covariance)': 5}
    f = f.sort_values('val_macro_f1')
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    x = np.arange(len(f))
    cols = [MAROON if 'one-vs-one' in n else (LIGHT if 'QDA' in n else GREY) for n in f.formulation]
    ax.bar(x, f.val_macro_f1, color=cols, width=0.62, hatch=None)
    for xi, (n, v) in enumerate(zip(f.formulation, f.val_macro_f1)):
        ax.text(xi, v + 0.0012, f'{v:.3f}', ha='center', fontsize=9.5, color=INK, fontweight='bold' if 'one-vs-one' in n else None)
        if n in cvmap:
            r = cv.iloc[cvmap[n]]
            ax.errorbar(xi + 0.22, r.cv5_macro_f1_mean, yerr=r.cv5_macro_f1_std, fmt='o', ms=4,
                        color=INK, capsize=2.5, lw=1)
    ax.axhline(0.9076, color=GOLD, lw=1.6, ls='--', label='Gaussian NB baseline (0.908)')
    ax.set_xticks(x, [short[n] for n in f.formulation], fontsize=9.2)
    ax.set_ylim(0.895, 0.945)
    ax.set_ylabel('Validation macro-F1')
    ax.grid(axis='y', color='#eeeeee')
    ax.set_axisbelow(True)
    ax.plot([], [], 'o', color=INK, ms=4, label='5-fold CV on Training, mean ± s.d.')
    ax.legend(loc='upper left', frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / 'W2_formulations.png')
    plt.close(fig)


def per_class(res, out):
    p = pd.read_csv(res / 'E6_per_class_validation.csv')
    w = p.pivot(index='class', columns='model', values='f1')
    order = w['Selected'].sort_values().index
    w = w.loc[order]
    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    y = np.arange(len(w))
    for col, c, lab, m in [('Gaussian NB baseline', GOLD, 'Gaussian NB (baseline)', 's'),
                           ('Best LDA', GREY, 'LDA (shrinkage 0.6)', 'D'),
                           ('Selected', MAROON, 'Selected: logistic OvO', 'o')]:
        ax.plot(w[col], y, m, color=c, ms=8, label=lab, mec='white', mew=1.2, zorder=3)
    for yi, (lo, hi) in enumerate(zip(w.min(axis=1), w.max(axis=1))):
        ax.plot([lo, hi], [yi, yi], color='#dddddd', lw=3, zorder=1)
    for yi, v in enumerate(w['Selected']):
        ax.text(1.013, yi, f'{v:.3f}', va='center', fontsize=9.3, color=INK)
    ax.set_yticks(y, w.index)
    ax.set_xlim(0.83, 1.035)
    ax.set_xlabel('Validation F1 per class')
    ax.grid(axis='x', color='#eeeeee')
    ax.set_axisbelow(True)
    ax.legend(loc='upper left', frameon=False, fontsize=8.8)
    fig.tight_layout()
    fig.savefig(out / 'W3_per_class_f1.png')
    plt.close(fig)


def confused_pairs(res, out):
    c = pd.read_csv(res / 'E6_confused_pairs_validation.csv').head(6).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    lab = [f'{t} → {p}' for t, p in zip(c.true, c.predicted)]
    cols = [MAROON if {'SIRA', 'DERMASON'} == {t, p} else (GOLD if {'BARBUNYA', 'CALI'} == {t, p} else GREY)
            for t, p in zip(c.true, c.predicted)]
    ax.barh(lab, c['count'], color=cols, height=0.6)
    for y, (v, s) in enumerate(zip(c['count'], c.share_of_true_class)):
        ax.text(v + 0.5, y, f'{v}  ({s:.1%} of true class)', va='center', fontsize=9.2)
    ax.set_xlim(0, c['count'].max() * 1.6)
    ax.set_xlabel('Validation errors of the selected model (153 in total)')
    ax.grid(axis='x', color='#eeeeee')
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / 'W4_confused_pairs.png')
    plt.close(fig)


def split_sensitivity(ws4, out):
    r = pd.read_csv(ws4 / 'G1_split_sensitivity_runs.csv')
    order = ['Gaussian NB (baseline)', 'LDA (shrinkage)', 'Logistic multinomial', 'Logistic OvO']
    cols = {'Gaussian NB (baseline)': GOLD, 'LDA (shrinkage)': GREY,
            'Logistic multinomial': GREY, 'Logistic OvO': MAROON}
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    rng = np.random.default_rng(0)
    for i, m in enumerate(order):
        v = r[r.model == m].macro_f1.to_numpy()
        ax.scatter(v, i + rng.uniform(-0.14, 0.14, len(v)), s=26, color=cols[m], alpha=0.85,
                   edgecolor='white', lw=0.6, zorder=3)
        ax.plot([v.mean()] * 2, [i - 0.3, i + 0.3], color=INK, lw=2, zorder=4)
        ax.text(0.951, i, f'{v.mean():.3f} ± {v.std(ddof=1):.3f}', va='center', fontsize=9.3)
    ax.set_yticks(range(4), ['Gaussian NB\n(baseline)', 'LDA\n(shrinkage 0.6)', 'Logistic\nmultinomial', 'Logistic\none-vs-one'])
    ax.set_xlim(0.893, 0.968)
    ax.set_xlabel('macro-F1 on the held-out 20% (20 stratified re-splits of Train + Validation)')
    ax.grid(axis='x', color='#eeeeee')
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / 'W5_split_sensitivity.png')
    plt.close(fig)


def transfer(ws4, out):
    t = pd.read_csv(ws4 / 'G2_transfer_results.csv')
    models = ['Logistic OvO', 'Logistic multinomial', 'LDA (shrinkage)', 'Gaussian NB (baseline)']
    cols = [MAROON, '#C25B7A', GREY, GOLD]
    labels = ['Logistic OvO', 'Logistic multinomial', 'LDA (shrinkage)', 'Gaussian NB (baseline)']
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.4), sharey=True)
    for ax, ds, note in zip(axes, ['Wine', 'Digits'], ['178 samples · 13 features · 3 classes · test n = 27',
                                                       '1,797 samples · 64 features · 10 classes · test n = 270']):
        s = t[t.dataset == ds].set_index('model').loc[models]
        ax.bar(range(4), s.test_macro_f1, color=cols, width=0.66)
        for i, v in enumerate(s.test_macro_f1):
            ax.text(i, v + 0.008, f'{v:.3f}', ha='center', fontsize=9)
        ax.set_title(ds, loc='left')
        ax.text(0, -0.13, note, transform=ax.transAxes, fontsize=8.6, color='#555')
        ax.set_xticks([])
        ax.set_ylim(0.6, 1.04)
        ax.grid(axis='y', color='#eeeeee')
        ax.set_axisbelow(True)
    axes[0].set_ylabel('test macro-F1 (that dataset)')
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in cols]
    fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False, fontsize=8.8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.9))
    fig.savefig(out / 'W6_transfer.png')
    plt.close(fig)


CLASSES = ['BARBUNYA', 'BOMBAY', 'CALI', 'DERMASON', 'HOROZ', 'SEKER', 'SIRA']


def test_confusion(ws3, out):
    cm = pd.read_csv(ws3 / 'F3_confusion_matrix_test.csv', index_col=0).loc[CLASSES, CLASSES].to_numpy()
    pct = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list('asu', ['#ffffff', MAROON])
    ax.imshow(pct, cmap=cmap, vmin=0, vmax=1)
    for i in range(7):
        for j in range(7):
            if cm[i, j]:
                ax.text(j, i, f'{cm[i, j]}\n{pct[i, j]:.1%}', ha='center', va='center', fontsize=8.6,
                        color='white' if pct[i, j] > 0.5 else INK)
    ax.set_xticks(range(7), CLASSES, rotation=35, ha='right')
    ax.set_yticks(range(7), CLASSES)
    ax.set_xlabel('Predicted class')
    ax.set_ylabel('True class')
    for s_ in ax.spines.values():
        s_.set_visible(False)
    fig.tight_layout()
    fig.savefig(out / 'W7_test_confusion_matrix.png')
    plt.close(fig)


def validation_vs_test(ws3, out):
    d = pd.read_csv(ws3 / 'F6_validation_vs_test.csv')
    labels = {'Selected': 'Logistic one-vs-one\n(selected)', 'Multinomial logistic': 'Logistic\nmultinomial',
              'Best LDA': 'LDA\n(shrinkage 0.6)', 'Gaussian NB baseline': 'Gaussian NB\n(baseline)'}
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    x = np.arange(len(d))
    ax.bar(x - 0.19, d.validation_macro_f1, 0.36, color=LIGHT, label='Validation (2,031)')
    ax.bar(x + 0.19, d.test_macro_f1, 0.36, color=[MAROON, GREY, GREY, GOLD], label='Test (2,032)')
    for xi, (v, t) in enumerate(zip(d.validation_macro_f1, d.test_macro_f1)):
        ax.text(xi - 0.19, v + 0.001, f'{v:.3f}', ha='center', fontsize=8.8, color='#555')
        ax.text(xi + 0.19, t + 0.001, f'{t:.3f}', ha='center', fontsize=9.2, color=INK, fontweight='bold')
    ax.set_xticks(x, [labels[m] for m in d.model], fontsize=9.2)
    ax.set_ylim(0.89, 0.945)
    ax.set_ylabel('macro-F1')
    ax.grid(axis='y', color='#eeeeee')
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc='upper right')
    fig.tight_layout()
    fig.savefig(out / 'W8_validation_vs_test.png')
    plt.close(fig)


def test_per_class(ws3, out):
    p = pd.read_csv(ws3 / 'F2_per_class_test.csv')
    w = p.pivot(index='class', columns='model', values='f1')
    w = w.loc[w['Selected'].sort_values().index]
    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    y = np.arange(len(w))
    for lo, hi, yi in zip(w.min(axis=1), w.max(axis=1), y):
        ax.plot([lo, hi], [yi, yi], color='#dddddd', lw=3, zorder=1)
    for col, c, lab, m in [('Gaussian NB baseline', GOLD, 'Gaussian NB (baseline)', 's'),
                           ('Best LDA', GREY, 'LDA (shrinkage 0.6)', 'D'),
                           ('Multinomial logistic', '#C25B7A', 'Logistic multinomial', '^'),
                           ('Selected', MAROON, 'Selected: logistic OvO', 'o')]:
        ax.plot(w[col], y, m, color=c, ms=8, label=lab, mec='white', mew=1.2, zorder=3)
    for yi, v in enumerate(w['Selected']):
        ax.text(1.013, yi, f'{v:.3f}', va='center', fontsize=9.3, color=INK)
    ax.set_yticks(y, w.index)
    ax.set_xlim(0.82, 1.035)
    ax.set_xlabel('Test F1 per class')
    ax.grid(axis='x', color='#eeeeee')
    ax.set_axisbelow(True)
    ax.legend(loc='upper left', frameon=False, fontsize=8.6)
    fig.tight_layout()
    fig.savefig(out / 'W9_test_per_class_f1.png')
    plt.close(fig)


def test_pairs(ws3, out):
    c = pd.read_csv(ws3 / 'F4_confused_pairs_test.csv').head(6).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    lab = [f'{t} → {p}' for t, p in zip(c.true, c.predicted)]
    cols = [MAROON if {'SIRA', 'DERMASON'} == {t, p} else (GOLD if {'BARBUNYA', 'CALI'} == {t, p} else GREY)
            for t, p in zip(c.true, c.predicted)]
    ax.barh(lab, c['count'], color=cols, height=0.6)
    for yy, (v, s_) in enumerate(zip(c['count'], c.share_of_true_class)):
        ax.text(v + 0.5, yy, f'{v}  ({s_:.1%} of true class)', va='center', fontsize=9.2)
    ax.set_xlim(0, c['count'].max() * 1.6)
    ax.set_xlabel('Test errors of the selected model (158 in total)')
    ax.grid(axis='x', color='#eeeeee')
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / 'W10_test_confused_pairs.png')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ws1-eda', required=True)
    ap.add_argument('--ws2-results', required=True)
    ap.add_argument('--ws3-results', default=None)
    ap.add_argument('--ws4-results', required=True)
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    class_distribution(Path(a.ws1_eda), out)
    formulations(Path(a.ws2_results), out)
    per_class(Path(a.ws2_results), out)
    confused_pairs(Path(a.ws2_results), out)
    split_sensitivity(Path(a.ws4_results), out)
    transfer(Path(a.ws4_results), out)
    if a.ws3_results:
        for f in (test_confusion, validation_vs_test, test_per_class, test_pairs):
            f(Path(a.ws3_results), out)
    print('figures written to', out)


if __name__ == '__main__':
    main()
