"""Dataset loading, RLE mask decoding, labels, and train/test splitting.

The Severstal competition stores one row per image and defect class.  A row's
``EncodedPixels`` column is a run-length encoded binary mask; an empty value
means that class is not present on that image.  An image can contain several
defect classes, so this is a multi-label problem.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow import keras

from steelguard.preprocess import DEFECT_CLASSES, load_and_preprocess_image

# Original Severstal strip images are 1600 x 256 pixels.
MASK_HEIGHT = 256
MASK_WIDTH = 1600
LABEL_COLUMNS = [f"class_{class_id}" for class_id in DEFECT_CLASSES]
CLASS_NAMES = [f"Class {class_id}" for class_id in DEFECT_CLASSES]


def decode_rle(encoded_pixels, height=MASK_HEIGHT, width=MASK_WIDTH):
    """Turn a Severstal run-length string back into a binary mask.

    Run-length values are 1-indexed and move down each column first
    (column-major order), which is why the reshape uses ``order="F"``.
    """
    mask = np.zeros(height * width, dtype=np.uint8)
    if not isinstance(encoded_pixels, str) or not encoded_pixels.strip():
        return mask.reshape((height, width), order="F")

    values = [int(value) for value in encoded_pixels.split()]
    if len(values) % 2 != 0:
        raise ValueError("EncodedPixels must contain start/length pairs.")

    for pair_index in range(0, len(values), 2):
        start = values[pair_index] - 1  # RLE positions are 1-indexed
        length = values[pair_index + 1]
        if start < 0 or length < 1 or start + length > mask.size:
            raise ValueError("EncodedPixels contains an out-of-range run.")
        mask[start : start + length] = 1

    return mask.reshape((height, width), order="F")


def read_train_csv(csv_path):
    """Read train.csv and check the three expected columns exist."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Could not find {csv_path}. Download the Severstal train.csv "
            "and place it in the dataset folder."
        )

    table = pd.read_csv(csv_path)
    expected = {"ImageId", "ClassId", "EncodedPixels"}
    missing = expected.difference(table.columns)
    if missing:
        raise ValueError(f"train.csv is missing columns: {sorted(missing)}")

    table["ClassId"] = table["ClassId"].astype(int)
    return table


def build_label_table(train_csv):
    """Create one row per image with a 0/1 label for each defect class.

    The masks are decoded here as well, so the label is only set when the RLE
    string really describes at least one defective pixel.
    """
    table = read_train_csv(train_csv)
    records = []

    for image_id, rows in table.groupby("ImageId", sort=True):
        labels = {column: 0 for column in LABEL_COLUMNS}
        for _, row in rows.iterrows():
            class_id = int(row["ClassId"])
            if class_id not in DEFECT_CLASSES:
                continue
            if str(row["EncodedPixels"]).strip():
                mask = decode_rle(row["EncodedPixels"])
                if mask.any():
                    labels[f"class_{class_id}"] = 1

        records.append({"ImageId": image_id, **labels})

    return pd.DataFrame(records)


def find_image_path(images_dir, image_id):
    """Find an image even if it was saved as .jpg, .jpeg, or .png."""
    images_dir = Path(images_dir)
    candidate = images_dir / image_id
    if candidate.exists():
        return candidate
    # train.csv always references .jpg, but the helper is forgiving.
    for suffix in (".jpg", ".jpeg", ".png"):
        candidate = images_dir / f"{Path(image_id).stem}{suffix}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Image {image_id} is missing from {images_dir}. "
        "Check the dataset/train_images folder."
    )


def _stratification_key(row):
    """Keep clean, class-3-only, and rarer defects balanced across the split."""
    present = tuple(
        class_id for class_id in DEFECT_CLASSES if row[f"class_{class_id}"] == 1
    )
    if not present:
        return "clean"
    if present == (3,):
        return "class_3_only"
    return "other_defect"


def split_dataframe(dataframe, validation_size=0.2, seed=42):
    """Split the labeled images 80/20 into training and validation sets.

    The split is stratified on clean / class-3-only / rarer-defect groups, so
    the 20% validation set keeps the same mix of classes as the full dataset.
    If stratification is impossible (for example on a tiny custom dataset), we
    fall back to a plain random split.
    """
    dataframe = dataframe.copy()
    dataframe["_split_key"] = dataframe.apply(_stratification_key, axis=1)

    can_stratify = (
        len(dataframe) >= 10
        and dataframe["_split_key"].value_counts().min() >= 2
    )
    train, validation = train_test_split(
        dataframe,
        test_size=validation_size,
        random_state=seed,
        shuffle=True,
        stratify=dataframe["_split_key"] if can_stratify else None,
    )

    for frame in (train, validation):
        frame.drop(columns=["_split_key"], inplace=True)
        frame.reset_index(drop=True, inplace=True)

    return train, validation


def compute_class_weights(dataframe):
    """Balance the four rare defect classes against clean steel.

    Steel with no defect is the majority.  ``pos_weight`` multiplies the loss
    of the positive examples of a class by negatives/positives, so the network
    cannot get a good score by simply predicting "no defect" everywhere.
    A class with no positive examples gets weight 1.0.
    """
    total_images = len(dataframe)
    weights = {}
    for class_id in DEFECT_CLASSES:
        positives = int(dataframe[f"class_{class_id}"].sum())
        negatives = total_images - positives
        weight = negatives / positives if positives > 0 else 1.0
        weights[str(class_id)] = round(min(weight, 20.0), 4)
    return weights


def load_dataset(dataset_dir, validation_size=0.2):
    """Load every valid image, build labels, and return train/validation."""
    dataset_dir = Path(dataset_dir)
    images_dir = dataset_dir / "train_images"
    csv_path = dataset_dir / "train.csv"

    if not images_dir.is_dir():
        raise FileNotFoundError(
            f"Could not find the image folder {images_dir}. "
            "See README.md for dataset download instructions."
        )

    labels = build_label_table(csv_path)

    # Keep only images that were actually downloaded.
    def image_exists(image_id):
        return (images_dir / image_id).exists() or any(
            (images_dir / f"{Path(image_id).stem}{suffix}").exists()
            for suffix in (".jpg", ".jpeg", ".png")
        )

    labels = labels[labels["ImageId"].apply(image_exists)].reset_index(drop=True)

    # The official Kaggle train.csv only lists images that contain a defect.
    # Any image on disk that is not listed has no annotations, which means it
    # is a clean plate.  Those images are part of the dataset too, so include
    # them instead of silently dropping them.
    known_images = set(labels["ImageId"])
    unlisted = sorted(
        path.name
        for path in images_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        and path.name not in known_images
    )
    if unlisted:
        print(f"Adding {len(unlisted)} unlisted (clean) images from train_images")
        clean_rows = pd.DataFrame(
            [{"ImageId": name, **{column: 0 for column in LABEL_COLUMNS}}
             for name in unlisted]
        )
        labels = pd.concat([labels, clean_rows], ignore_index=True)

    if labels.empty:
        raise ValueError(
            "No labeled images found. Put images in dataset/train_images "
            "and make sure train.csv references their file names."
        )

    print(f"Loaded {len(labels)} labeled images from {dataset_dir}")
    print(
        "Images per class: "
        + ", ".join(
            f"class {class_id}={int(labels[f'class_{class_id}'].sum())}"
            for class_id in DEFECT_CLASSES
        )
    )
    print(f"Clean images: {int((labels[LABEL_COLUMNS].sum(axis=1) == 0).sum())}")

    return split_dataframe(labels, validation_size=validation_size)


class SteelImageDataset(keras.utils.PyDataset):
    """Keras dataset that loads and preprocesses images batch by batch.

    Loading on demand keeps memory low, even for the full dataset.  Every
    image goes through ``load_and_preprocess_image``, the same function the
    Flask app uses at prediction time.
    """

    def __init__(
        self,
        dataframe,
        images_dir,
        batch_size=32,
        shuffle=False,
        seed=42,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.dataframe = dataframe.reset_index(drop=True)
        self.images_dir = Path(images_dir)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.random = np.random.default_rng(seed)
        self.order = np.arange(len(self.dataframe))
        if self.shuffle:
            self.random.shuffle(self.order)

    def __len__(self):
        return math.ceil(len(self.dataframe) / self.batch_size)

    def __getitem__(self, index):
        start = index * self.batch_size
        stop = min(start + self.batch_size, len(self.dataframe))
        rows = self.dataframe.iloc[self.order[start:stop]]

        images = np.stack(
            [
                load_and_preprocess_image(find_image_path(self.images_dir, image_id))
                for image_id in rows["ImageId"]
            ]
        )
        labels = rows[LABEL_COLUMNS].to_numpy(dtype=np.float32)
        return images, labels

    def on_epoch_end(self):
        if self.shuffle:
            self.random.shuffle(self.order)
