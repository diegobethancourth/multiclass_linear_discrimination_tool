"""Create an optional slide figure from the already-computed WS3 test metrics."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["BARBUNYA", "BOMBAY", "CALI", "DERMASON", "HOROZ", "SEKER", "SIRA"]
MODELS = ["Selected", "Multinomial logistic", "Best LDA", "Gaussian NB baseline"]
LABELS = ["OvO logistic\n(selected)", "Multinomial\nlogistic", "Best LDA", "Gaussian NB\n(baseline)"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    data = pd.read_csv(args.out_dir / "results/F2_per_class_test.csv")
    if len(data) != 28 or set(data["model"]) != set(MODELS) or set(data["class"]) != set(CLASSES):
        raise ValueError("Expected one result per model and bean class (28 rows).")
    scores = data.pivot(index="class", columns="model", values="f1").loc[CLASSES, MODELS]
    supports = data.pivot(index="class", columns="model", values="support").loc[CLASSES, MODELS]
    if not np.isfinite(scores.to_numpy()).all() or not ((scores >= 0) & (scores <= 1)).all().all():
        raise ValueError("Invalid F1 scores.")
    if not supports.eq(supports.iloc[:, 0], axis=0).all().all():
        raise ValueError("Test class supports disagree between models.")
    overall = pd.read_csv(args.out_dir / "results/F1_overall_test.csv").set_index("model")
    if not np.allclose(scores.mean(), overall.loc[MODELS, "macro_f1"], atol=1e-12, rtol=0):
        raise ValueError("Per-class F1 scores do not reproduce overall macro-F1.")
    if supports.iloc[:, 0].sum() != 2032:
        raise ValueError("Unexpected test sample count.")

    fig, ax = plt.subplots(figsize=(11.5, 6.4), layout="constrained")
    image = ax.imshow(scores, cmap="Blues", vmin=0.8, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(MODELS)), LABELS, fontsize=12)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(CLASSES)), [f"{name}  ({int(supports.iloc[i, 0])})" for i, name in enumerate(CLASSES)], fontsize=12)
    ax.tick_params(length=0, pad=10)
    for i in range(len(CLASSES)):
        for j in range(len(MODELS)):
            value = scores.iloc[i, j]
            ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=15,
                    color="white" if value >= 0.93 else "#102a43", fontweight="bold" if j == 0 else "normal")
    ax.set_xticks(np.arange(-0.5, len(MODELS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(CLASSES), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", bottom=False, left=False, top=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Class support (test sample count) is shown in parentheses.", fontsize=11, labelpad=12)
    colorbar = fig.colorbar(image, ax=ax, shrink=0.87, pad=0.035, ticks=[0.8, 0.85, 0.9, 0.95, 1.0])
    colorbar.set_label("F1 score", fontsize=12)
    fig.suptitle("Per-class F1 on the held-out test set", fontsize=20, fontweight="bold")
    figure_dir = args.out_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    output = figure_dir / "F8_optional_per_class_f1_all_models.png"
    fig.savefig(output, dpi=220, facecolor="white")
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
