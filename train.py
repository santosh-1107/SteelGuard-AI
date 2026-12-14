"""Train the SteelGuard AI custom CNN on the Severstal dataset.

Examples:
    python train.py
    python train.py --epochs 15 --batch-size 32

The trained model is written to model/steel_defect_model.keras.  Real
evaluation numbers and training curves are written to model/ and static/images/
so the dashboard never has to invent them.
"""

import argparse
from pathlib import Path

from steelguard import HISTORY_PATH, METRICS_PATH, MODEL_PATH
from steelguard.training import run_training

DATASET_HELP = """
Dataset not found or incomplete.

Expected layout:
    dataset/
    ├── train.csv
    └── train_images/
        ├── 0002cc93b.jpg
        └── ...

Download the competition data from Kaggle:
    https://www.kaggle.com/c/severstal-steel-defect-detection/data

Then copy train.csv and the train_images folder into dataset/.
This project already includes a small real sample, so training should work
without downloading anything else.
""".strip()


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Train the SteelGuard AI steel surface defect CNN."
    )
    parser.add_argument(
        "--dataset-dir",
        default="dataset",
        help="Folder containing train.csv and train_images (default: dataset)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
        help="Maximum number of training epochs (default: 15)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Images per training batch (default: 32)",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=4,
        help="Early-stopping patience in epochs (default: 4)",
    )
    parser.add_argument(
        "--model-path",
        default=str(MODEL_PATH),
        help="Where to save the trained .keras model",
    )
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    dataset_dir = Path(arguments.dataset_dir)

    print("=" * 62)
    print(" SteelGuard AI - custom CNN training")
    print("=" * 62)
    print(f"Dataset:    {dataset_dir.resolve()}")
    print(f"Epochs:     {arguments.epochs} (early stopping enabled)")
    print(f"Batch size: {arguments.batch_size}")
    print("Device:     CPU is supported")
    print()

    try:
        model, history, metrics = run_training(
            dataset_dir=dataset_dir,
            epochs=arguments.epochs,
            batch_size=arguments.batch_size,
            model_path=Path(arguments.model_path),
            metrics_path=METRICS_PATH,
            history_path=HISTORY_PATH,
            images_dir=Path("static") / "images",
            patience=arguments.patience,
        )
    except FileNotFoundError:
        print(DATASET_HELP)
        raise SystemExit(1)
    except ValueError as error:
        print(f"Could not train: {error}")
        print(DATASET_HELP)
        raise SystemExit(1)

    print()
    print("=" * 62)
    print(" Training finished")
    print("=" * 62)
    print(f"Model saved:            {arguments.model_path}")
    print(f"Epochs run:             {len(history.history['loss'])}")
    print(f"Validation binary acc:  {metrics['validation_binary_accuracy']:.3f}")
    print(f"Validation exact match: {metrics['exact_match_accuracy']:.3f}")
    print(f"Validation macro F1:    {metrics['macro_f1']:.3f}")
    print()
    print("Per-class scores on the held-out validation set:")
    for class_id, values in metrics["per_class"].items():
        print(
            f"  Class {class_id}: precision={values['precision']:.3f} "
            f"recall={values['recall']:.3f} F1={values['f1_score']:.3f} "
            f"(support={values['support']})"
        )
    print()
    print("Start the dashboard with:  python app.py")
    return model


if __name__ == "__main__":
    main()
