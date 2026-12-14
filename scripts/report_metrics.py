"""Print a readable training report from model/metrics.json.

Run after training:
    python scripts/report_metrics.py
"""

import json
from pathlib import Path

METRICS_PATH = Path("model/metrics.json")


def main():
    if not METRICS_PATH.exists():
        raise SystemExit("No metrics yet. Run 'python train.py' first.")

    metrics = json.loads(METRICS_PATH.read_text())
    dataset = metrics.get("dataset", {})

    print("=" * 64)
    print(" SteelGuard AI - training report")
    print("=" * 64)
    print(f"Trained at:            {metrics.get('trained_at', 'unknown')}")
    print(f"Epochs trained:        {metrics.get('epochs_trained')}")
    print()
    print(f"Dataset:               {dataset.get('name', 'Severstal')}")
    print(f"Total dataset images:  {dataset.get('total_images')}")
    print(f"Training images:       {dataset.get('train_images')}")
    print(f"Validation images:     {dataset.get('validation_images')}")
    print(f"Clean images:          {dataset.get('clean_images')}")
    print(f"Storage size:          {dataset.get('image_size')}")
    print()
    print("Images containing each defect category (whole dataset):")
    for class_id, count in dataset.get("class_counts", {}).items():
        print(f"  Class {class_id}: {count}")
    print()

    weights = metrics.get("class_weights")
    if weights:
        print("Positive loss weights (class imbalance handling):")
        print("  " + ", ".join(f"class {k}={v}" for k, v in weights.items()))
        print()

    accuracy = metrics.get("validation_binary_accuracy")
    print(f"Validation binary accuracy: {accuracy:.4f}" if accuracy is not None else "")
    print(f"Validation macro F1:        {metrics.get('macro_f1'):.4f}")
    print(f"Exact-match accuracy:       {metrics.get('exact_match_accuracy'):.4f}")
    print(f"Validation loss:            {metrics.get('validation_loss'):.4f}")
    print(f"Evaluated on:               {metrics.get('validation_samples')} images")
    print()
    print(f"{'Class':8s} {'Precision':>10s} {'Recall':>8s} {'F1':>8s} {'Support':>8s}")
    for class_id, values in metrics.get("per_class", {}).items():
        print(
            f"{'Class ' + class_id:8s} {values['precision']:>10.4f} "
            f"{values['recall']:>8.4f} {values['f1_score']:>8.4f} "
            f"{values['support']:>8d}"
        )
    thresholds = Path("model/thresholds.json")
    report_path = Path("model/threshold_report.json")
    if thresholds.exists() and report_path.exists():
        report = json.loads(report_path.read_text())
        before, after = report["before"], report["after"]
        print()
        print("Threshold tuning (per class, optimised for F1):")
        print(f"{'Class':8s} {'Thr':>6s} {'Prec':>7s} {'Rec':>7s} {'F1':>7s}  ->  "
              f"{'Thr':>6s} {'Prec':>7s} {'Rec':>7s} {'F1':>7s}")
        for class_name in ("Class 1", "Class 2", "Class 3", "Class 4"):
            b, a = before[class_name], after[class_name]
            print(
                f"{class_name:8s} {b['threshold']:>6.2f} {b['precision']:>7.3f} "
                f"{b['recall']:>7.3f} {b['f1_score']:>7.3f}  ->  "
                f"{a['threshold']:>6.2f} {a['precision']:>7.3f} "
                f"{a['recall']:>7.3f} {a['f1_score']:>7.3f}"
            )
        print(f"{'macro':8s} {'0.50':>6s} {'':>7s} {'':>7s} {before['macro_f1']:>7.3f}  ->  "
              f"{'tuned':>6s} {'':>7s} {'':>7s} {after['macro_f1']:>7.3f}")
        check = report["split_half_check"]
        print(
            "Split-half check: "
            f"{check['mean_baseline_macro_f1']:.3f} -> {check['mean_tuned_macro_f1']:.3f}"
            " (tuned on one half, scored on the other)"
        )
    print("=" * 64)


if __name__ == "__main__":
    main()
