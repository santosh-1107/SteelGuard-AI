"""Model loading and prediction helpers used by the Flask application."""

import json
import time
from io import BytesIO
from pathlib import Path

import numpy as np

from steelguard import PROJECT_ROOT
from steelguard.preprocess import (
    DEFECT_CLASSES,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    load_and_preprocess_image,
)

# Fallback when no tuned threshold file exists yet.  A class is reported as
# detected when its probability reaches its own threshold.
PREDICTION_THRESHOLD = 0.5
THRESHOLDS_PATH = PROJECT_ROOT / "model" / "thresholds.json"


def load_thresholds(path=THRESHOLDS_PATH):
    """Read the tuned per-class thresholds saved by scripts/tune_thresholds.py.

    Returns a dict with a threshold per class id plus bookkeeping.  If the file
    is missing or unreadable the app keeps working with a flat 0.5 cut-off.
    """
    config = {
        "thresholds": {class_id: PREDICTION_THRESHOLD for class_id in DEFECT_CLASSES},
        "source": "default 0.5",
        "tuned": False,
    }
    path = Path(path)
    if not path.exists():
        return config

    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        thresholds = {
            int(class_id): float(value)
            for class_id, value in saved.get("thresholds", {}).items()
            if int(class_id) in DEFECT_CLASSES
        }
    except (OSError, ValueError, TypeError):
        return config

    if len(thresholds) != len(DEFECT_CLASSES):
        return config

    config.update(
        {
            "thresholds": thresholds,
            "source": "tuned on validation set",
            "tuned": True,
            "macro_f1": saved.get("tuned_macro_f1"),
            "baseline_macro_f1": saved.get("baseline_macro_f1"),
            "tuned_at": saved.get("tuned_at"),
        }
    )
    return config


def load_model(model_path):
    """Load the trained Keras model from disk."""
    from tensorflow import keras

    # Importing the module registers the custom weighted loss used in training,
    # so the saved model deserializes without extra kwargs.
    import steelguard.model  # noqa: F401

    return keras.models.load_model(model_path)


def predict_image(model, image_bytes, threshold_config=None):
    """Run the CNN on raw image bytes and return JSON-friendly results.

    The preprocessing function is the same one used during training, which
    prevents train/serve mismatch.
    """
    start_time = time.perf_counter()

    threshold_config = threshold_config or load_thresholds()
    class_thresholds = threshold_config["thresholds"]

    pixels = load_and_preprocess_image(BytesIO(image_bytes))
    batch = np.expand_dims(pixels, axis=0)  # shape: (1, 128, 128, 3)
    probabilities = model.predict(batch, verbose=0)[0]

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    predictions = []
    for index, class_id in enumerate(DEFECT_CLASSES):
        probability = float(np.clip(probabilities[index], 0.0, 1.0))
        threshold = float(class_thresholds[class_id])
        predictions.append(
            {
                "class_id": class_id,
                "name": f"Class {class_id}",
                "probability": round(probability, 4),
                "percentage": round(probability * 100, 1),
                "threshold": round(threshold, 2),
                "detected": probability >= threshold,
            }
        )

    detected_classes = [
        result["class_id"] for result in predictions if result["detected"]
    ]

    return {
        "predictions": predictions,
        "thresholds": {
            str(class_id): round(float(value), 2)
            for class_id, value in class_thresholds.items()
        },
        "threshold_source": threshold_config["source"],
        "overall": {
            "defect_detected": bool(detected_classes),
            "label": "Defect Detected" if detected_classes else "No Defect",
            "detected_classes": detected_classes,
            "detected_count": len(detected_classes),
            "max_probability": round(
                max(result["probability"] for result in predictions), 4
            ),
        },
        "input_size": [IMAGE_WIDTH, IMAGE_HEIGHT],
        "inference_ms": round(elapsed_ms, 1),
    }
