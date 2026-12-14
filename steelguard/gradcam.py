"""Grad-CAM explanations for the SteelGuard CNN.

Grad-CAM answers "which parts of this image pushed the model toward this class?"
It uses the gradients of one class score with respect to the last convolutional
feature map, which is the standard, model-agnostic technique.  The network is
used exactly as trained — nothing is recompiled, retrained, or modified.

The architecture is unchanged: the heatmap comes from ``conv_3`` (the 128-filter
layer), because it keeps spatial information that the Flatten/Dense head loses.
"""

import base64
import io

import numpy as np
import tensorflow as tf
from PIL import Image

from steelguard.preprocess import (
    DEFECT_CLASSES,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    load_and_preprocess_image,
)

LAST_CONV_LAYER = "conv_3"
OUTPUT_LAYER = "defect_probabilities"
DISPLAY_WIDTH = 640  # keep the returned PNGs small
OVERLAY_ALPHA = 0.45

def compute_heatmap(model, batch, class_index):
    """Return a 0–1 heatmap (one value per conv cell) for one class.

    The layers are called in order inside the gradient tape so we can keep the
    ``conv_3`` feature map and still reach the sigmoid outputs.  The weights and
    architecture are the trained ones — this is a read-only explanation.
    """
    batch = tf.convert_to_tensor(batch, dtype=tf.float32)

    with tf.GradientTape() as tape:
        activations = batch
        conv_outputs = None
        for layer in model.layers:
            activations = layer(activations, training=False)
            if layer.name == LAST_CONV_LAYER:
                conv_outputs = activations
        class_score = activations[:, class_index]

    if conv_outputs is None:
        raise RuntimeError(f"Layer {LAST_CONV_LAYER} was not found in the model.")
    gradients = tape.gradient(class_score, conv_outputs)
    if gradients is None:
        raise RuntimeError("Could not compute gradients for Grad-CAM.")

    # Weight each feature map by the average gradient it contributed.
    weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_outputs[0] * weights, axis=-1)

    # Grad-CAM keeps only the features that support the class.
    heatmap = tf.maximum(heatmap, 0.0)
    maximum = tf.reduce_max(heatmap)
    if float(maximum) > 0:
        heatmap = heatmap / maximum
    return heatmap.numpy().astype(np.float32)


def _colorize(heatmap):
    """Apply a compact blue → cyan → yellow → red map without extra imports."""
    values = np.clip(heatmap, 0.0, 1.0)
    red = np.clip(1.5 - np.abs(values * 4.0 - 3.0), 0.0, 1.0)
    green = np.clip(1.5 - np.abs(values * 4.0 - 2.0), 0.0, 1.0)
    blue = np.clip(1.5 - np.abs(values * 4.0 - 1.0), 0.0, 1.0)
    return np.stack([red, green, blue], axis=-1)


def _to_base64_png(image):
    """Encode a PIL image as a data-URI ready PNG string."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _display_size(width, height, target_width=DISPLAY_WIDTH):
    if width <= target_width:
        return width, height
    scale = target_width / width
    return target_width, max(1, int(round(height * scale)))


def explain_prediction(model, image_bytes, class_id):
    """Build the original image and a Grad-CAM overlay for one class.

    Returns a dict with base64 PNGs and the class metadata, ready for JSON.
    """
    class_id = int(class_id)
    if class_id not in DEFECT_CLASSES:
        raise ValueError(f"Unknown class id {class_id}")

    pixels = load_and_preprocess_image(io.BytesIO(image_bytes))
    batch = np.expand_dims(pixels, axis=0)
    class_index = DEFECT_CLASSES.index(class_id)

    heatmap = compute_heatmap(model, batch, class_index)

    # Resize the heatmap to the image, blend, and send both views side by side.
    with Image.open(io.BytesIO(image_bytes)) as source:
        original = source.convert("RGB")

    size = _display_size(*original.size)
    original_small = original.resize(size, Image.Resampling.LANCZOS)

    heat_image = Image.fromarray((heatmap * 255).astype(np.uint8))
    heat_image = heat_image.resize(size, Image.Resampling.BILINEAR)
    heat_values = np.asarray(heat_image, dtype=np.float32) / 255.0

    base = np.asarray(original_small, dtype=np.float32) / 255.0
    colored = _colorize(heat_values)

    # Fade the colour in with the heat itself.  A flat 45% blend would tint
    # every zero-importance pixel blue, which suggests attention where there is
    # none.  With a per-pixel alpha, untouched areas stay exactly as uploaded.
    alpha = np.power(np.clip(heat_values, 0.0, 1.0), 0.75) * OVERLAY_ALPHA
    alpha = alpha[..., np.newaxis]
    blended = np.clip(base * (1 - alpha) + colored * alpha, 0.0, 1.0)
    overlay = Image.fromarray((blended * 255).astype(np.uint8))

    return {
        "class_id": class_id,
        "class_name": f"Class {class_id}",
        "original_image": _to_base64_png(original_small),
        "overlay_image": _to_base64_png(overlay),
        "layer": LAST_CONV_LAYER,
        "input_size": [IMAGE_WIDTH, IMAGE_HEIGHT],
    }
