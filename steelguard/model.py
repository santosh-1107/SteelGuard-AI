"""The custom convolutional neural network used by SteelGuard AI.

This model is built from scratch with Keras.  No pretrained weights are used.
The architecture follows the project specification exactly:

    Conv2D(32) -> MaxPool -> Conv2D(64) -> MaxPool -> Conv2D(128) -> MaxPool
    -> Flatten -> Dense(128) -> Dropout(0.5) -> Dense(4, sigmoid)
"""

import keras
import tensorflow as tf
from tensorflow.keras import layers


@keras.saving.register_keras_serializable(package="SteelGuard")
class WeightedBinaryCrossentropy(keras.losses.Loss):
    """Binary crossentropy with a per-class weight for the positive label.

    Defective plates are much rarer than clean ones, and class 2 is especially
    rare.  Weighting the positive term keeps the network from ignoring the
    small classes while leaving the architecture untouched.
    """

    def __init__(self, positive_weights=(1.0, 1.0, 1.0, 1.0), name="weighted_bce"):
        super().__init__(name=name)
        self.positive_weights = [float(weight) for weight in positive_weights]

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, y_pred.dtype)
        weights = tf.constant(self.positive_weights, dtype=y_pred.dtype)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        positive = -y_true * tf.math.log(y_pred) * weights
        negative = -(1.0 - y_true) * tf.math.log(1.0 - y_pred)
        return tf.reduce_mean(positive + negative)

    def get_config(self):
        return {"positive_weights": self.positive_weights, "name": self.name}


def build_cnn_model(compile_model=True, positive_weights=None):
    """Create the four-label steel defect classifier.

    Set ``compile_model=False`` to build the same network without an optimizer
    when exporting a compact inference-only .keras file.
    """
    model = keras.Sequential(
        [
            keras.Input(shape=(128, 128, 3), name="steel_surface"),
            # Layer 1: learn simple edges and surface texture.
            layers.Conv2D(
                32, (3, 3), padding="same", activation="relu", name="conv_1"
            ),
            layers.MaxPooling2D((2, 2), name="pool_1"),
            # Layer 2: combine edges into larger scratch / patch patterns.
            layers.Conv2D(
                64, (3, 3), padding="same", activation="relu", name="conv_2"
            ),
            layers.MaxPooling2D((2, 2), name="pool_2"),
            # Layer 3: higher-level defect features.
            layers.Conv2D(
                128, (3, 3), padding="same", activation="relu", name="conv_3"
            ),
            layers.MaxPooling2D((2, 2), name="pool_3"),
            layers.Flatten(name="flatten"),
            layers.Dense(128, activation="relu", name="dense_features"),
            layers.Dropout(0.5, name="dropout"),
            # Four independent probabilities, one per defect category.
            layers.Dense(4, activation="sigmoid", name="defect_probabilities"),
        ],
        name="steelguard_cnn",
    )

    if compile_model:
        loss = "binary_crossentropy"
        if positive_weights is not None:
            loss = WeightedBinaryCrossentropy(positive_weights)
        model.compile(
            optimizer="adam",
            loss=loss,
            metrics=["binary_accuracy"],
        )
    return model
