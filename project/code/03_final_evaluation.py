"""WS3: evaluate the four locked WS2 pipelines without fitting anything."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.stats import binomtest
import sklearn
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    ConfusionMatrixDisplay, f1_score, precision_recall_fscore_support,
)

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["Area", "Perimeter", "MajorAxisLength", "MinorAxisLength",
            "AspectRation", "Eccentricity", "ConvexArea", "EquivDiameter",
            "Extent", "Solidity", "roundness", "Compactness", "ShapeFactor1",
            "ShapeFactor2", "ShapeFactor3", "ShapeFactor4"]
CLASSES = ["BARBUNYA", "BOMBAY", "CALI", "DERMASON", "HOROZ", "SEKER", "SIRA"]
MODELS = {
    "Selected": "ws2_selected_pipeline.joblib",
    "Multinomial logistic": "ws2_multinomial_logreg_pipeline.joblib",
    "Best LDA": "ws2_best_lda_pipeline.joblib",
    "Gaussian NB baseline": "ws2_baseline_gaussian_nb_pipeline.joblib",
}
SAVED_COLUMNS = {"Selected": "y_pred_selected", "Best LDA": "y_pred_best_lda",
                 "Gaussian NB baseline": "y_pred_gnb_baseline"}


def read_partition(data_dir, partition, manifest):
    path = data_dir / f"DryBean_{partition}.csv"
    data = pd.read_csv(path)
    if list(data.columns) != FEATURES + ["Class"]:
        raise ValueError(f"Unexpected columns: {path}")
    if len(data) != manifest["counts"][partition]:
        raise ValueError(f"Unexpected row count: {path}")
    if data["Class"].value_counts().to_dict() != manifest["class_counts"][partition]:
        raise ValueError(f"Unexpected class counts: {path}")
    if data.isna().any().any() or not np.isfinite(data[FEATURES].to_numpy()).all():
        raise ValueError(f"Missing or nonfinite values: {path}")
    return data[FEATURES], data["Class"].to_numpy()


def evaluate(models, features, labels):
    predictions = {"y_true": labels}
    rows = []
    class_rows = []
    for name, pipeline in models.items():
        # The inputs are raw. Each pipeline contains its own training-fitted scaler.
        predicted = pipeline.predict(features)
        predictions[name] = predicted
        rows.append({"model": name, "accuracy": accuracy_score(labels, predicted),
                     "macro_f1": f1_score(labels, predicted, labels=CLASSES, average="macro"),
                     "balanced_accuracy": balanced_accuracy_score(labels, predicted),
                     "correct": int(np.sum(labels == predicted)), "n": len(labels)})
        precision, recall, f1, support = precision_recall_fscore_support(
            labels, predicted, labels=CLASSES, zero_division=0)
        for index, bean in enumerate(CLASSES):
            class_rows.append({"model": name, "class": bean, "precision": precision[index],
                               "recall": recall[index], "f1": f1[index], "support": int(support[index])})
    return pd.DataFrame(rows), pd.DataFrame(class_rows), pd.DataFrame(predictions)


def mcnemar(predictions):
    selected_correct = predictions["Selected"] == predictions["y_true"]
    rows = []
    for name in list(MODELS)[1:]:
        other_correct = predictions[name] == predictions["y_true"]
        n01 = int((selected_correct & ~other_correct).sum())
        n10 = int((~selected_correct & other_correct).sum())
        p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
        rows.append({"comparison": f"Selected vs {name}", "selected_right_other_wrong": n01,
                     "selected_wrong_other_right": n10, "exact_mcnemar_p": p,
                     "significant_at_0.05": p < 0.05})
    return pd.DataFrame(rows)


def verify_validation(overall, predictions, model_card, reference_dir):
    baseline = pd.read_csv(reference_dir / "E0_baselines.csv")
    baseline = baseline[baseline["family"] == "Gaussian Naive Bayes"].iloc[0]
    expected = {
        "Selected": model_card["validation_metrics"],
        "Multinomial logistic": model_card["multinomial_runner_up"],
        "Best LDA": model_card["best_lda_alternative"],
        "Gaussian NB baseline": baseline,
    }
    saved = pd.read_csv(reference_dir / "validation_predictions.csv")
    if not np.array_equal(saved["y_true"], predictions["y_true"]):
        raise ValueError("Validation label order differs from WS2.")
    rows = []
    for _, row in overall.iterrows():
        name = row["model"]
        reference = expected[name]
        acc_diff = abs(row["accuracy"] - reference["val_acc"])
        f1_diff = abs(row["macro_f1"] - reference["val_macro_f1"])
        mismatch = None
        if name in SAVED_COLUMNS:
            mismatch = int((predictions[name] != saved[SAVED_COLUMNS[name]]).sum())
        if acc_diff > 1e-12 or f1_diff > 1e-12 or mismatch not in (None, 0):
            raise ValueError(f"Validation reproduction failed: {name}")
        rows.append({"model": name, "ws2_accuracy": reference["val_acc"],
                     "reproduced_accuracy": row["accuracy"], "ws2_macro_f1": reference["val_macro_f1"],
                     "reproduced_macro_f1": row["macro_f1"], "prediction_mismatches": mismatch,
                     "status": "PASS"})
    # The multinomial row-level predictions were not saved by WS2; also check the paired tests.
    original = model_card["mcnemar_validation"]
    for index, row in mcnemar(predictions).iterrows():
        for key in ["selected_right_other_wrong", "selected_wrong_other_right", "exact_mcnemar_p"]:
            if not np.isclose(row[key], original[index][key], rtol=0, atol=1e-12):
                raise ValueError(f"Validation McNemar check failed: {row['comparison']}")
    return pd.DataFrame(rows)


def analyze_errors(predictions):
    matrix = confusion_matrix(predictions["y_true"], predictions["Selected"], labels=CLASSES)
    total_errors = int(matrix.sum() - np.trace(matrix))
    directed = []
    pairs = []
    for i, actual in enumerate(CLASSES):
        for j, predicted in enumerate(CLASSES):
            if i != j and matrix[i, j] > 0:
                directed.append({"true": actual, "predicted": predicted, "count": int(matrix[i, j]),
                                 "share_of_true_class": matrix[i, j] / matrix[i].sum(),
                                 "share_of_all_errors": matrix[i, j] / total_errors})
            if i < j and matrix[i, j] + matrix[j, i] > 0:
                count = int(matrix[i, j] + matrix[j, i])
                pairs.append({"class_a": actual, "class_b": predicted, "a_to_b": int(matrix[i, j]),
                              "b_to_a": int(matrix[j, i]), "total": count,
                              "share_of_all_errors": count / total_errors})
    return (matrix, pd.DataFrame(directed).sort_values("count", ascending=False, kind="stable"),
            pd.DataFrame(pairs).sort_values("total", ascending=False, kind="stable"))


def make_figures(matrix, per_class, comparison, figure_dir):
    fig, ax = plt.subplots(figsize=(8.5, 7))
    ConfusionMatrixDisplay(matrix, display_labels=CLASSES).plot(ax=ax, cmap="Blues", colorbar=True,
                                                               values_format="d", xticks_rotation=40)
    ax.set(title="Selected OvO logistic regression — Test confusion matrix",
           xlabel="Predicted bean variety", ylabel="Actual bean variety")
    fig.tight_layout()
    fig.savefig(figure_dir / "F3_confusion_matrix_test.png", dpi=200)
    plt.close(fig)
    normalized = matrix / matrix.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    ConfusionMatrixDisplay(normalized, display_labels=CLASSES).plot(ax=ax, cmap="Blues", colorbar=True,
                                                                   values_format=".1%", xticks_rotation=40)
    ax.set(title="Selected model — Test confusion matrix (row-normalized)",
           xlabel="Predicted bean variety", ylabel="Actual bean variety")
    fig.tight_layout()
    fig.savefig(figure_dir / "F3_confusion_matrix_test_normalized.png", dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    selected = per_class[per_class["model"] == "Selected"]
    bars = ax.bar(selected["class"], selected["f1"])
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in selected["f1"]], padding=3, fontsize=9)
    ax.set(title="Selected model — Test F1 by class", ylabel="F1 score", ylim=(0, 1.10))
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(figure_dir / "F2_per_class_f1_test.png", dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    positions = np.arange(len(comparison))
    for offset, key, label in [(-0.18, "validation_macro_f1", "Validation"),
                               (0.18, "test_macro_f1", "Test")]:
        bars = ax.bar(positions + offset, comparison[key], width=0.36, label=label)
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in comparison[key]], fontsize=9, padding=2)
    ax.set(xticks=positions, xticklabels=["OvO logistic", "Multinomial", "LDA", "Gaussian NB"],
           ylabel="Macro-F1", ylim=(0, 1.10), title="Validation and held-out Test performance")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(figure_dir / "F6_validation_vs_test.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "02_Datasets")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "outputs/model")
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "inputs/ws2_reference")
    parser.add_argument("--manifest", type=Path, default=ROOT / "inputs/split_manifest.json")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--partition", choices=["validation", "test"], default="validation")
    parser.add_argument("--confirm-locked", action="store_true", help="Confirm model selection is frozen.")
    parser.add_argument("--allow-version-mismatch", action="store_true", help="Allow only after validation checks pass; results need matching-version verification.")
    args = parser.parse_args()
    if args.partition == "test" and not args.confirm_locked:
        parser.error("Test requires --confirm-locked.")
    card = json.loads((args.model_dir / "model_card.json").read_text())
    manifest = json.loads(args.manifest.read_text())
    expected_version = card["environment"]["scikit-learn"]
    if sklearn.__version__ != expected_version and not args.allow_version_mismatch:
        parser.error(f"WS2 used scikit-learn {expected_version}; found {sklearn.__version__}. Use matching version or explicitly allow mismatch.")
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        models = {name: joblib.load(args.model_dir / file) for name, file in MODELS.items()}
    result_dir = args.out_dir / "results"
    figure_dir = args.out_dir / "figures"
    result_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    # Validation is always verified before opening Test.
    x_val, y_val = read_partition(args.data_dir, "Validation", manifest)
    val, val_classes, val_predictions = evaluate(models, x_val, y_val)
    verification = verify_validation(val, val_predictions, card, args.reference_dir)
    verification.to_csv(result_dir / "validation_verification.csv", index=False)
    val.to_csv(result_dir / "validation_metrics.csv", index=False)
    mcnemar(val_predictions).to_csv(result_dir / "validation_mcnemar.csv", index=False)
    print("Validation checks passed for all four frozen pipelines.")
    audit = {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
             "ws2_scikit-learn": expected_version, "numpy": np.__version__, "pandas": pd.__version__,
             "scipy": scipy.__version__, "joblib": joblib.__version__, "validation_verified": True,
             "partition": args.partition, "model_refitted": False, "raw_features": True,
             "version_warnings": sorted({str(w.message) for w in captured}),
             "model_sha256": {file: hashlib.sha256((args.model_dir / file).read_bytes()).hexdigest()
                              for file in MODELS.values()},
             "validation_sha256": hashlib.sha256((args.data_dir / "DryBean_Validation.csv").read_bytes()).hexdigest()}
    if args.partition == "test":
        x_test, y_test = read_partition(args.data_dir, "Test", manifest)
        test, per_class, predictions = evaluate(models, x_test, y_test)
        matrix, directed, pairs = analyze_errors(predictions)
        comparison = val[["model", "accuracy", "macro_f1", "balanced_accuracy"]].merge(
            test[["model", "accuracy", "macro_f1", "balanced_accuracy"]], on="model", suffixes=("_validation", "_test"))
        comparison = comparison.rename(columns={f"{metric}_{partition}": f"{partition}_{metric}"
                    for metric in ["accuracy", "macro_f1", "balanced_accuracy"] for partition in ["validation", "test"]})
        comparison["macro_f1_gap_test_minus_validation"] = comparison["test_macro_f1"] - comparison["validation_macro_f1"]
        test.to_csv(result_dir / "F1_overall_test.csv", index=False)
        per_class.to_csv(result_dir / "F2_per_class_test.csv", index=False)
        pd.DataFrame(matrix, index=CLASSES, columns=CLASSES).rename_axis("actual").to_csv(result_dir / "F3_confusion_matrix_test.csv")
        directed.to_csv(result_dir / "F4_confused_pairs_test.csv", index=False)
        pairs.to_csv(result_dir / "F4_bidirectional_pairs_test.csv", index=False)
        mcnemar(predictions).to_csv(result_dir / "F5_mcnemar_test.csv", index=False)
        comparison.to_csv(result_dir / "F6_validation_vs_test.csv", index=False)
        predictions.to_csv(result_dir / "test_predictions.csv", index=False)
        val_classes.merge(per_class, on=["model", "class"], suffixes=("_validation", "_test")).to_csv(
            result_dir / "F7_per_class_validation_vs_test.csv", index=False)
        make_figures(matrix, per_class, comparison, figure_dir)
        audit["test_sha256"] = hashlib.sha256((args.data_dir / "DryBean_Test.csv").read_bytes()).hexdigest()
        print(test.to_string(index=False))
    (result_dir / "evaluation_audit.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
