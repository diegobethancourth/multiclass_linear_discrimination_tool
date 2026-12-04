"""Multiclass linear discrimination workflow (RAS 585, Team 4).

The same steps as the course project, for any table with numeric features
and one class column: de-duplicate, stratified 70/15/15 split, Pipeline
(scaler, model) fitted on Training, selection by Validation macro-F1,
one evaluation on Test, McNemar tests.

Runs in the browser (Pyodide) through run(csv_text, target) and from the
command line: python app/analysis.py data.csv [--target Class]
"""
import io, json, math, sys, time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier, OneVsOneClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import GaussianNB
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score, confusion_matrix
import warnings

warnings.filterwarnings("ignore")
LINEAR = {"LDA", "Logistic softmax", "Logistic one-vs-rest", "Logistic one-vs-one", "Linear SVM"}


def read_table(text):
    if text.lstrip().lower().startswith(("@relation", "%")):
        lines = text.splitlines()
        cols, rows, data = [], [], False
        for ln in lines:
            s = ln.strip()
            if not s or s.startswith("%"):
                continue
            if s.lower().startswith("@attribute"):
                cols.append(s.split()[1].strip("'\""))
            elif s.lower().startswith("@data"):
                data = True
            elif data:
                rows.append([v.strip().strip("'\"") for v in s.split(",")])
        df = pd.DataFrame(rows, columns=cols)
        for c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="ignore")
        return df
    sep = ";" if text.splitlines()[0].count(";") > text.splitlines()[0].count(",") else ","
    return pd.read_csv(io.StringIO(text), sep=sep)


def guess_target(df):
    for c in df.columns:
        if c.strip().lower() in ("class", "label", "target", "variety", "y"):
            return c
    obj = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    return obj[-1] if obj else df.columns[-1]


def mcnemar(y, a, b):
    ra, rb = a == y, b == y
    n01, n10 = int(np.sum(ra & ~rb)), int(np.sum(~ra & rb))
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return n01, n10, min(1.0, 2 * tail)


def pipe(model, scale=True):
    return Pipeline([("scaler", StandardScaler()), ("model", model)]) if scale else Pipeline([("model", model)])


def grid(quick=True):
    Cs = [0.1, 1, 10, 100] if quick else [0.01, 0.1, 1, 10, 100, 1000]
    g = []
    for s in [0.0, 0.2, 0.4, 0.6, 0.8]:
        g.append(("LDA", f"shrinkage {s}", lambda s=s: LinearDiscriminantAnalysis(solver="lsqr", shrinkage=s)))
    for C in Cs:
        g.append(("Logistic softmax", f"C = {C:g}", lambda C=C: LogisticRegression(C=C, max_iter=2000)))
    for C in Cs[1:]:
        g.append(("Logistic one-vs-rest", f"C = {C:g}", lambda C=C: OneVsRestClassifier(LogisticRegression(C=C, max_iter=2000))))
        g.append(("Logistic one-vs-one", f"C = {C:g}", lambda C=C: OneVsOneClassifier(LogisticRegression(C=C, max_iter=2000))))
    g.append(("Linear SVM", "C = 1", lambda: LinearSVC(C=1.0, max_iter=5000)))
    g.append(("Gaussian NB", "baseline", lambda: GaussianNB()))
    g.append(("QDA", "reg 0.1 (non-linear reference)", lambda: QuadraticDiscriminantAnalysis(reg_param=0.1)))
    g.append(("Majority class", "baseline", lambda: DummyClassifier(strategy="most_frequent")))
    return g


def run(text, target=None, seed=42, quick=True, progress=None):
    t0 = time.time()
    say = progress or (lambda m: None)
    df = read_table(text)
    target = target or guess_target(df)
    feats = [c for c in df.columns if c != target and pd.api.types.is_numeric_dtype(df[c])]
    if len(feats) < 2:
        raise ValueError("Need at least two numeric feature columns.")
    df = df[feats + [target]].dropna()
    n_raw = len(df)
    df = df.drop_duplicates()
    n_dup = n_raw - len(df)
    counts = df[target].astype(str).value_counts()
    if counts.min() < 7:
        raise ValueError(f"Class '{counts.idxmin()}' has only {counts.min()} rows; every class needs at least 7 for a 70/15/15 stratified split.")
    X, y = df[feats].to_numpy(float), df[target].astype(str).to_numpy()
    classes = sorted(counts.index.tolist())
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=seed)
    Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.50, stratify=ytmp, random_state=seed)
    say(f"Split: Training {len(ytr)}, Validation {len(yva)}, Test {len(yte)}")

    corr = np.corrcoef(Xtr, rowvar=False)
    iu = np.triu_indices(len(feats), 1)
    top = sorted(zip(np.abs(corr[iu]), corr[iu], iu[0], iu[1]), reverse=True)[:5]
    std = Xtr.std(axis=0)

    # scaling study
    say("Scaling study")
    sc = {}
    for name, mk in [("LDA", lambda: LinearDiscriminantAnalysis()), ("Logistic, C = 1", lambda: LogisticRegression(C=1, max_iter=1000))]:
        row = {}
        for lab, s in [("none", False), ("standard", True)]:
            m = pipe(mk(), s).fit(Xtr, ytr)
            p = m.predict(Xva)
            it = getattr(m.named_steps["model"], "n_iter_", None)
            row[lab] = {"macro_f1": f1_score(yva, p, average="macro"), "converged": None if it is None else bool(np.max(it) < 1000), "pred": p}
        row["identical"] = bool(np.all(row["none"]["pred"] == row["standard"]["pred"]))
        for lab in ("none", "standard"):
            row[lab].pop("pred")
        sc[name] = row

    # model grid on Validation
    rows, fitted = [], {}
    g = grid(quick)
    for i, (fam, setting, mk) in enumerate(g):
        say(f"Fitting {i + 1}/{len(g)}: {fam} ({setting})")
        m = pipe(mk()).fit(Xtr, ytr)
        p = m.predict(Xva)
        rows.append({"family": fam, "setting": setting, "linear": fam in LINEAR,
                     "val_macro_f1": f1_score(yva, p, average="macro"), "val_accuracy": accuracy_score(yva, p)})
        fitted[(fam, setting)] = (m, p)

    def best(fam):
        c = [r for r in rows if r["family"] == fam]
        return max(c, key=lambda r: (r["val_macro_f1"], r["val_accuracy"])) if c else None

    sel = max([r for r in rows if r["linear"]], key=lambda r: (r["val_macro_f1"], r["val_accuracy"]))
    path = [{"C": float(r["setting"].split("= ")[1]), "val_macro_f1": r["val_macro_f1"]} for r in rows if r["family"] == "Logistic softmax"]

    frozen = [("Selected", sel)]
    for fam in ("Logistic softmax", "LDA", "Gaussian NB"):
        b = best(fam)
        if b and (b["family"], b["setting"]) != (sel["family"], sel["setting"]):
            frozen.append((fam, b))
    say("Test evaluation (once)")
    test, preds = [], {}
    for lab, r in frozen:
        m, pv = fitted[(r["family"], r["setting"])]
        pt = m.predict(Xte)
        preds[lab] = (pv, pt)
        test.append({"role": lab, "model": f"{r['family']} ({r['setting']})", "val_macro_f1": r["val_macro_f1"],
                     "test_macro_f1": f1_score(yte, pt, average="macro"), "test_accuracy": accuracy_score(yte, pt),
                     "test_balanced_accuracy": balanced_accuracy_score(yte, pt), "correct": int(np.sum(pt == yte))})
    mc = []
    for lab, _ in frozen[1:]:
        for part, yy, k in (("Validation", yva, 0), ("Test", yte, 1)):
            n01, n10, p = mcnemar(yy, preds["Selected"][k], preds[lab][k])
            mc.append({"vs": lab, "partition": part, "n01": n01, "n10": n10, "p": p})

    pt = preds["Selected"][1]
    cm = confusion_matrix(yte, pt, labels=classes)
    pcv = f1_score(yva, preds["Selected"][0], average=None, labels=classes)
    pct = f1_score(yte, pt, average=None, labels=classes)
    errs = int(np.sum(pt != yte))
    pairs = []
    for i in range(len(classes)):
        for j in range(i + 1, len(classes)):
            n = int(cm[i, j] + cm[j, i])
            if n:
                pairs.append({"a": classes[i], "b": classes[j], "errors": n, "share": n / max(errs, 1)})
    pairs.sort(key=lambda d: -d["errors"])

    lda = LinearDiscriminantAnalysis(n_components=min(2, len(classes) - 1)).fit(StandardScaler().fit(Xtr).transform(Xtr), ytr)
    Z = lda.transform(StandardScaler().fit(Xtr).transform(Xva))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(yva), size=min(1500, len(yva)), replace=False)
    ld = [[float(Z[i, 0]), float(Z[i, 1]) if Z.shape[1] > 1 else 0.0, y_] for i, y_ in zip(idx, yva[idx])]

    return {
        "target": target, "features": feats, "classes": classes,
        "n_raw": n_raw, "n_duplicates": n_dup, "n": len(df), "counts": {c: int(counts[c]) for c in classes},
        "imbalance": float(counts.max() / counts.min()),
        "split": {"train": len(ytr), "validation": len(yva), "test": len(yte)},
        "top_correlations": [{"a": feats[i], "b": feats[j], "r": float(r)} for _, r, i, j in top],
        "std_ratio": float(std.max() / max(std.min(), 1e-12)),
        "scaling": sc, "grid": rows, "selected": sel, "path": path,
        "test": test, "mcnemar": mc, "confusion": cm.tolist(),
        "per_class": [{"class": c, "val_f1": float(a), "test_f1": float(b)} for c, a, b in zip(classes, pcv, pct)],
        "pairs": pairs[:6], "test_errors": errs, "ld": ld,
        "ld_ratio": [float(v) for v in getattr(lda, "explained_variance_ratio_", [0, 0])[:2]],
        "seconds": time.time() - t0,
    }


def to_json(res):
    return json.dumps(res, default=lambda o: o.item() if hasattr(o, "item") else str(o))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("csv"); ap.add_argument("--target"); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--full", action="store_true", help="wider C grid"); ap.add_argument("--out", default="results.json")
    a = ap.parse_args()
    r = run(open(a.csv, encoding="utf-8").read(), a.target, a.seed, not a.full, progress=print)
    open(a.out, "w").write(to_json(r))
    s = r["selected"]
    print(f"\nSelected: {s['family']} ({s['setting']}), Validation macro-F1 {s['val_macro_f1']:.3f}")
    for t in r["test"]:
        print(f"  {t['role']:<18} Test macro-F1 {t['test_macro_f1']:.3f}  accuracy {t['test_accuracy']:.3f}")
    print(f"Results written to {a.out}")
