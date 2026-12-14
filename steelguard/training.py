"""Training, evaluation, and report generation for the SteelGuard CNN."""

import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report
from tensorflow import keras

from steelguard import HISTORY_PATH, METRICS_PATH, MODEL_PATH
from steelguard.data import (
    CLASS_NAMES,
    LABEL_COLUMNS,
    SteelImageDataset,
    compute_class_weights,
    load_dataset,
)
from steelguard.model import build_cnn_model
from steelguard.preprocess import IMAGE_HEIGHT, IMAGE_WIDTH

PLOT_BACKGROUND = "#0e1726"
PLOT_GRID = "#26364c"
PLOT_BLUE = "#38bdf8"
PLOT_AMBER = "#fbbf24"
PLOT_TEXT = "#cbd5e1"


def set_random_seed(seed=42):
    """Make a training run as repeatable as TensorFlow allows."""
    keras.utils.set_random_seed(seed)


def train_model(
    train_dataframe,
    validation_dataframe,
    images_dir,
    epochs=15,
    batch_size=32,
    model_path=MODEL_PATH,
    patience=4,
    verbose=2,
    positive_weights=None,
):
    """Fit the custom CNN and save the best checkpoint.

    ``positive_weights`` comes from ``compute_class_weights`` and balances the
    rare defect classes in the loss.
    """
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    train_dataset = SteelImageDataset(
        train_dataframe,
        images_dir,
        batch_size=batch_size,
        shuffle=True,
        seed=42,
    )
    validation_dataset = SteelImageDataset(
        validation_dataframe,
        images_dir,
        batch_size=batch_size,
        shuffle=False,
    )

    model = build_cnn_model(positive_weights=positive_weights)
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=0,
        ),
    ]

    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=epochs,
        callbacks=callbacks,
        verbose=verbose,
    )

    # Export a lean inference model (same architecture and weights, without
    # optimizer slots), so the checkpoint stays small enough to ship.
    save_inference_model(model, model_path)
    return model, history


def save_inference_model(model, model_path):
    """Save architecture + weights only, using the modern .keras format."""
    export_model = build_cnn_model(compile_model=False)
    export_model.set_weights(model.get_weights())
    export_model.save(model_path)


def evaluate_model(model, validation_dataframe, images_dir, batch_size=32):
    """Measure the trained model on the complete held-out validation split."""
    validation_dataset = SteelImageDataset(
        validation_dataframe, images_dir, batch_size=batch_size, shuffle=False
    )

    results = model.evaluate(validation_dataset, verbose=0, return_dict=True)
    loss = results["loss"]
    binary_accuracy = next(
        value for key, value in results.items() if "accuracy" in key
    )
    probabilities = model.predict(validation_dataset, verbose=0)

    true_labels = validation_dataframe[LABEL_COLUMNS].to_numpy(dtype=int)
    predicted_labels = (probabilities >= 0.5).astype(int)

    report = classification_report(
        true_labels,
        predicted_labels,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    exact_matches = np.all(predicted_labels == true_labels, axis=1)

    per_class = {}
    for class_id in range(1, 5):
        class_report = report[f"Class {class_id}"]
        per_class[str(class_id)] = {
            "precision": round(float(class_report["precision"]), 4),
            "recall": round(float(class_report["recall"]), 4),
            "f1_score": round(float(class_report["f1-score"]), 4),
            "support": int(class_report["support"]),
        }

    return {
        "validation_samples": int(len(validation_dataframe)),
        "validation_loss": round(float(loss), 4),
        "validation_binary_accuracy": round(float(binary_accuracy), 4),
        "exact_match_accuracy": round(float(exact_matches.mean()), 4),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "threshold": 0.5,
        "per_class": per_class,
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def dataset_information(labels, train_dataframe, validation_dataframe):
    """Summarize the data so the dashboard can show real numbers."""
    class_counts = {
        str(class_id): int(labels[f"class_{class_id}"].sum())
        for class_id in range(1, 5)
    }
    clean_images = int((labels[LABEL_COLUMNS].sum(axis=1) == 0).sum())

    return {
        "name": "Severstal Steel Defect Detection",
        "total_images": int(len(labels)),
        "train_images": int(len(train_dataframe)),
        "validation_images": int(len(validation_dataframe)),
        "clean_images": clean_images,
        "class_counts": class_counts,
        "image_size": [IMAGE_WIDTH, IMAGE_HEIGHT],
        "labels": "multi-label (4 independent classes)",
        "validation_split": round(
            len(validation_dataframe) / max(len(labels), 1), 3
        ),
    }


def save_training_plots(history, output_dir):
    """Write validation accuracy and loss curves as PNG files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    values = history.history if hasattr(history, "history") else history
    epochs = range(1, len(values["loss"]) + 1)
    accuracy_key = "binary_accuracy" if "binary_accuracy" in values else "accuracy"

    for metric, filename, title, ylabel in (
        (accuracy_key, "training_accuracy.png", "Training vs validation accuracy", "Binary accuracy"),
        ("loss", "training_loss.png", "Training vs validation loss", "Binary crossentropy"),
    ):
        figure, axis = plt.subplots(figsize=(7.2, 3.8), facecolor=PLOT_BACKGROUND)
        axis.set_facecolor(PLOT_BACKGROUND)
        axis.plot(
            epochs, values[metric], color=PLOT_BLUE, linewidth=2.4,
            marker="o", markersize=3, label=f"Training {metric.replace('_', ' ')}",
        )
        axis.plot(
            epochs, values[f"val_{metric}"], color=PLOT_AMBER, linewidth=2.4,
            marker="o", markersize=3, label=f"Validation {metric.replace('_', ' ')}",
        )
        axis.set_title(title, loc="left", pad=14, color=PLOT_TEXT)
        axis.set_xlabel("Epoch", color=PLOT_TEXT)
        axis.set_ylabel(ylabel, color=PLOT_TEXT)
        if metric != "loss":
            axis.set_ylim(0, 1.02)
        axis.grid(True, color=PLOT_GRID, alpha=0.5, linewidth=0.7)
        axis.tick_params(colors=PLOT_TEXT)
        for spine in axis.spines.values():
            spine.set_color(PLOT_GRID)
        legend = axis.legend(frameon=False, loc="lower right" if metric != "loss" else "upper right")
        for text in legend.get_texts():
            text.set_color(PLOT_TEXT)
        figure.tight_layout()
        figure.savefig(output_dir / filename, dpi=150, facecolor=PLOT_BACKGROUND)
        plt.close(figure)


def save_reports(
    history,
    metrics,
    metrics_path=METRICS_PATH,
    history_path=HISTORY_PATH,
    images_dir=None,
):
    """Save metrics JSON, history JSON, and both training plots."""
    metrics_path = Path(metrics_path)
    history_path = Path(history_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    history_values = {
        key: [round(float(value), 4) for value in sequence]
        for key, sequence in history.history.items()
    }
    history_values["epochs_trained"] = len(history.history["loss"])

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    with history_path.open("w", encoding="utf-8") as file:
        json.dump(history_values, file, indent=2)

    if images_dir is not None:
        save_training_plots(history, images_dir)

    print(f"Saved metrics to {metrics_path}")
    print(f"Saved training history to {history_path}")


def run_training(
    dataset_dir="dataset",
    epochs=15,
    batch_size=32,
    model_path=MODEL_PATH,
    metrics_path=METRICS_PATH,
    history_path=HISTORY_PATH,
    images_dir=None,
    patience=4,
):
    """Full pipeline: load data, split, train, evaluate, and save reports."""
    import pandas as pd

    set_random_seed(42)
    train_dataframe, validation_dataframe = load_dataset(dataset_dir)
    labels = pd.concat(
        [train_dataframe, validation_dataframe], ignore_index=True
    )
    positive_weights = compute_class_weights(train_dataframe)
    print(f"Positive class weights: {positive_weights}")

    model, history = train_model(
        train_dataframe,
        validation_dataframe,
        Path(dataset_dir) / "train_images",
        epochs=epochs,
        batch_size=batch_size,
        model_path=model_path,
        patience=patience,
        positive_weights=list(positive_weights.values()),
    )

    metrics = evaluate_model(
        model, validation_dataframe, Path(dataset_dir) / "train_images", batch_size
    )
    metrics["class_weights"] = positive_weights
    metrics["dataset"] = dataset_information(
        labels, train_dataframe, validation_dataframe
    )
    metrics["epochs_trained"] = len(history.history["loss"])
    metrics["trained_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    metrics["model_name"] = "SteelGuard CNN"
    metrics["model_file"] = Path(model_path).name

    save_reports(
        history,
        metrics,
        metrics_path=metrics_path,
        history_path=history_path,
        images_dir=images_dir,
    )

    return model, history, metrics
