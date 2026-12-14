"""Tune the decision threshold for every defect class.

The model outputs four independent sigmoid probabilities.  A single global 0.5
cut-off is rarely best for imbalanced labels, so this script:

1. runs the trained CNN once over the complete held-out validation split,
2. builds precision-recall curves for all four classes,
3. sweeps thresholds and keeps the one with the best F1 per class,
4. compares 0.5 against the tuned values, including a split-half check so the
   improvement is not just fitting the tuning set,
5. writes model/thresholds.json (used by the Flask app) and a report.

Usage:
    python scripts/tune_thresholds.py --dataset-dir /home/ubuntu/datasets/severstal
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# Allow running this file directly (python scripts/tune_thresholds.py).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

from steelguard import MODEL_PATH, PROJECT_ROOT
from steelguard.data import CLASS_NAMES, LABEL_COLUMNS, SteelImageDataset, load_dataset
from steelguard.inference import load_model

GLOBAL_THRESHOLD = 0.5
GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)
THRESHOLDS_PATH = PROJECT_ROOT / "model" / "thresholds.json"
PROBABILITIES_PATH = PROJECT_ROOT / "model" / "validation_probabilities.npz"
REPORT_PATH = PROJECT_ROOT / "model" / "threshold_report.json"
PLOT_PATH = PROJECT_ROOT / "static" / "images" / "precision_recall.png"

PLOT_BG = "#0e1726"
PLOT_GRID = "#26364c"
PLOT_TEXT = "#cbd5e1"
CLASS_COLORS = ["#38bdf8", "#34d399", "#fbbf24", "#f472b6"]


def compute_split(validation_dataframe, images_dir, batch_size=64):
    """Return (probabilities, true labels) for the validation split."""
    dataset = SteelImageDataset(
        validation_dataframe, images_dir, batch_size=batch_size, shuffle=False
    )
    probabilities = model_predict(dataset)
    true_labels = validation_dataframe[LABEL_COLUMNS].to_numpy(dtype=int)
    return probabilities, true_labels


def model_predict(dataset):
    return load_model(MODEL_PATH).predict(dataset, verbose=0)


def scores_at(probabilities, true_labels, thresholds):
    """Per-class precision/recall/F1 for a list of four thresholds."""
    rows = {}
    for index, class_name in enumerate(CLASS_NAMES):
        predicted = (probabilities[:, index] >= thresholds[index]).astype(int)
        rows[class_name] = {
            "threshold": float(round(thresholds[index], 2)),
            "precision": float(precision_score(true_labels[:, index], predicted, zero_division=0)),
            "recall": float(recall_score(true_labels[:, index], predicted, zero_division=0)),
            "f1_score": float(f1_score(true_labels[:, index], predicted, zero_division=0)),
            "predicted_positive": int(predicted.sum()),
        }
    rows["macro_f1"] = float(
        np.mean([rows[name]["f1_score"] for name in CLASS_NAMES])
    )
    return rows


def best_threshold(probabilities, true_labels):
    """Threshold with the highest F1 for one class (ties go to the lower one)."""
    curve_precision, curve_recall, curve_thresholds = precision_recall_curve(
        true_labels, probabilities
    )
    # precision_recall_curve returns one more precision/recall point than
    # thresholds; the last point is the degenerate "predict nothing" case.
    f1_values = []
    for precision, recall in zip(curve_precision[:-1], curve_recall[:-1]):
        f1_values.append(
            0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        )
    f1_values = np.asarray(f1_values)
    best_index = int(np.argmax(f1_values))
    threshold = float(curve_thresholds[best_index])
    # Snap to the sweep grid so the saved config is readable.
    snapped = float(GRID[np.argmin(np.abs(GRID - threshold))])
    return snapped, float(f1_values[best_index])


def save_pr_plot(probabilities, true_labels, tuned, output=PLOT_PATH):
    """One precision-recall panel per defect class."""
    output.parent.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(2, 2, figsize=(10.5, 7.4), facecolor=PLOT_BG)
    for index, axis in enumerate(axes.ravel()):
        axis.set_facecolor(PLOT_BG)
        precision, recall, _ = precision_recall_curve(
            true_labels[:, index], probabilities[:, index]
        )
        average_precision = average_precision_score(
            true_labels[:, index], probabilities[:, index]
        )
        axis.plot(recall, precision, color=CLASS_COLORS[index], linewidth=2.4)
        axis.fill_between(recall, precision, color=CLASS_COLORS[index], alpha=0.12)

        # Mark the baseline 0.5 operating point and the tuned one.
        base = tuned["before"][CLASS_NAMES[index]]
        best = tuned["after"][CLASS_NAMES[index]]
        axis.scatter(
            [base["recall"]], [base["precision"]], s=55, color="#94a3b8",
            edgecolor=PLOT_BG, zorder=5, label=f"0.50 (F1 {base['f1_score']:.2f})",
        )
        axis.scatter(
            [best["recall"]], [best["precision"]], s=70, color="#f8fafc",
            edgecolor=CLASS_COLORS[index], linewidth=1.6, zorder=6,
            label=f"tuned {best['threshold']:.2f} (F1 {best['f1_score']:.2f})",
        )

        positives = int(true_labels[:, index].sum())
        axis.set_title(
            f"{CLASS_NAMES[index]}  ·  AP {average_precision:.3f}  ·  n+ {positives}",
            loc="left", color=PLOT_TEXT, fontsize=10, pad=10,
        )
        axis.set_xlabel("Recall", color=PLOT_TEXT, fontsize=9)
        axis.set_ylabel("Precision", color=PLOT_TEXT, fontsize=9)
        axis.set_xlim(0, 1.01)
        axis.set_ylim(0, 1.02)
        axis.grid(True, color=PLOT_GRID, alpha=0.55, linewidth=0.7)
        axis.tick_params(colors=PLOT_TEXT, labelsize=8)
        for spine in axis.spines.values():
            spine.set_color(PLOT_GRID)
        legend = axis.legend(frameon=False, loc="lower left", fontsize=8)
        for text in legend.get_texts():
            text.set_color(PLOT_TEXT)

    figure.suptitle(
        "Precision-recall by defect class (held-out validation set)",
        color=PLOT_TEXT, fontsize=12, x=0.02, ha="left",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(output, dpi=150, facecolor=PLOT_BG)
    plt.close(figure)
    print(f"Saved {output}")


def split_half_check(probabilities, true_labels, tuned_thresholds):
    """Tune on one half of the validation set, score the other half.

    This guards against reporting a gain that only exists on the images used
    for tuning.  Both directions are averaged.
    """
    indices = np.arange(len(probabilities))
    halves = [(indices[0::2], indices[1::2]), (indices[1::2], indices[0::2])]
    macros = []
    for tune_index, test_index in halves:
        thresholds = [
            best_threshold(probabilities[tune_index, i], true_labels[tune_index, i])[0]
            for i in range(4)
        ]
        after = scores_at(
            probabilities[test_index], true_labels[test_index], thresholds
        )
        before = scores_at(
            probabilities[test_index], true_labels[test_index],
            [GLOBAL_THRESHOLD] * 4,
        )
        macros.append(
            {
                "tuned_macro_f1": round(after["macro_f1"], 4),
                "baseline_macro_f1": round(before["macro_f1"], 4),
            }
        )
    return {
        "folds": macros,
        "mean_tuned_macro_f1": round(float(np.mean([m["tuned_macro_f1"] for m in macros])), 4),
        "mean_baseline_macro_f1": round(float(np.mean([m["baseline_macro_f1"] for m in macros])), 4),
    }


def parse_arguments():
    parser = argparse.ArgumentParser(description="Tune per-class thresholds.")
    parser.add_argument("--dataset-dir", default="dataset")
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    dataset_dir = Path(arguments.dataset_dir)
    images_dir = dataset_dir / "train_images"

    if not MODEL_PATH.exists():
        raise SystemExit("model/steel_defect_model.keras is missing. Run train.py first.")

    _, validation_dataframe = load_dataset(dataset_dir)
    print(f"Validation images: {len(validation_dataframe)}")

    probabilities, true_labels = compute_split(
        validation_dataframe, images_dir, arguments.batch_size
    )
    np.savez_compressed(
        PROBABILITIES_PATH,
        probabilities=probabilities,
        labels=true_labels,
        image_ids=validation_dataframe["ImageId"].to_numpy(),
    )
    print(f"Saved validation predictions to {PROBABILITIES_PATH}")

    tuned_thresholds = []
    for index in range(4):
        threshold, _ = best_threshold(probabilities[:, index], true_labels[:, index])
        tuned_thresholds.append(threshold)

    before = scores_at(probabilities, true_labels, [GLOBAL_THRESHOLD] * 4)
    after = scores_at(probabilities, true_labels, tuned_thresholds)
    tuned = {"before": before, "after": after}
    save_pr_plot(probabilities, true_labels, tuned)

    averages = {
        "average_precision": {
            CLASS_NAMES[i]: round(
                float(average_precision_score(true_labels[:, i], probabilities[:, i])), 4
            )
            for i in range(4)
        }
    }

    fold_check = split_half_check(probabilities, true_labels, tuned_thresholds)
    improvement = after["macro_f1"] - before["macro_f1"]

    config = {
        "thresholds": {
            str(class_id): tuned_thresholds[class_id - 1] for class_id in range(1, 5)
        },
        "default_threshold": GLOBAL_THRESHOLD,
        "metric": "best per-class F1 on the held-out validation set",
        "validation_images": int(len(validation_dataframe)),
        "baseline_macro_f1": round(before["macro_f1"], 4),
        "tuned_macro_f1": round(after["macro_f1"], 4),
        "macro_f1_gain": round(improvement, 4),
        "tuned_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_file": MODEL_PATH.name,
        "dataset": str(dataset_dir),
    }
    THRESHOLDS_PATH.write_text(json.dumps(config, indent=2))

    report = {
        "baseline_threshold": GLOBAL_THRESHOLD,
        "tuned_thresholds": config["thresholds"],
        "before": before,
        "after": after,
        "average_precision": averages["average_precision"],
        "split_half_check": fold_check,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2))

    print()
    print(f"{'Class':8s} {'Thr':>6s} {'Prec':>7s} {'Rec':>7s} {'F1':>7s}   ->  "
          f"{'Thr':>6s} {'Prec':>7s} {'Rec':>7s} {'F1':>7s}")
    for class_name in CLASS_NAMES:
        b, a = before[class_name], after[class_name]
        print(
            f"{class_name:8s} {b['threshold']:>6.2f} {b['precision']:>7.3f} "
            f"{b['recall']:>7.3f} {b['f1_score']:>7.3f}   ->  "
            f"{a['threshold']:>6.2f} {a['precision']:>7.3f} "
            f"{a['recall']:>7.3f} {a['f1_score']:>7.3f}"
        )
    print(
        f"{'macro':8s} {'0.50':>6s} {'':>7s} {'':>7s} {before['macro_f1']:>7.3f}"
        f"   ->  {'tuned':>6s} {'':>7s} {'':>7s} {after['macro_f1']:>7.3f}"
    )
    print()
    print(f"Macro F1 gain: {improvement:+.4f}")
    print(
        "Split-half check (tune on half, score the other half): "
        f"{fold_check['mean_baseline_macro_f1']:.4f} -> "
        f"{fold_check['mean_tuned_macro_f1']:.4f}"
    )
    print(f"Saved {THRESHOLDS_PATH}")
    print(f"Saved {REPORT_PATH}")


if __name__ == "__main__":
    main()
