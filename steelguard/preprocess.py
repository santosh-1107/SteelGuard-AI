"""Image preprocessing shared by training, the notebook, and Flask."""

from pathlib import Path

import numpy as np
from PIL import Image

# Every image is resized to this exact shape and scaled to 0-1.
IMAGE_HEIGHT = 128
IMAGE_WIDTH = 128
IMAGE_SIZE = (IMAGE_WIDTH, IMAGE_HEIGHT)
DEFECT_CLASSES = (1, 2, 3, 4)


def load_and_preprocess_image(image_source):
    """Open an image and turn it into a normalized 128 x 128 x 3 array.

    ``image_source`` can be a file path, a file object, or a BytesIO buffer.
    Training and prediction both call this function, so the model always sees
    the same kind of input.
    """
    with Image.open(image_source) as image:
        # Some steel images are grayscale or have transparency.  Convert to
        # RGB so the model's three input channels are always valid.
        image = image.convert("RGB")
        image = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
        pixels = np.asarray(image, dtype=np.float32) / 255.0

    return pixels


def preprocess_many(image_paths):
    """Load several image paths into one NumPy batch."""
    images = [load_and_preprocess_image(Path(path)) for path in image_paths]
    return np.stack(images, axis=0)
