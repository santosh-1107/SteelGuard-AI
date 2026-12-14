"""Build the small bundled Severstal sample used by SteelGuard AI.

The full competition dataset is downloaded from Kaggle and placed in
``dataset/`` (see README).  This helper recreates the *small* sample that is
shipped with the project so the demo can run immediately.  It pulls real
Severstal images and annotations from the public FiftyOne export on Hugging
Face and writes the standard competition format:

    dataset/train_images/*.jpg
    dataset/train.csv   (ImageId, ClassId, EncodedPixels)

Masks in that export use pixel value N for defect class N, so the RLE strings
written here are the original per-class annotations.  Images are limited to a
few hundred to keep the repository small; train a fresh model on the full
Kaggle download for production quality.

Usage:
    python scripts/build_sample_dataset.py
"""

import base64
import concurrent.futures
import io
import json
import os
import random
import urllib.request
import zlib

import numpy as np
import pandas as pd
from PIL import Image

HF_BASE = (
    "https://huggingface.co/datasets/Voxel51/severstal_steel_defects/"
    "resolve/main/"
)
SAMPLES_URL = HF_BASE + "samples.json"
OUT_DIR = "dataset"
LIMITS = {1: 80, 2: 80, 3: 120, 4: 80}  # per defect class
CLEAN_LIMIT = 80
JPEG_QUALITY = 60  # keep the bundled sample small
SEED = 42


def rle_encode(mask):
    """Encode a binary mask as a Severstal-style run-length string."""
    pixels = mask.flatten(order="F")
    pixels = np.concatenate([[0], pixels, [0]])
    changes = np.where(pixels[1:] != pixels[:-1])[0] + 1
    changes[1::2] -= changes[::2]
    return " ".join(str(int(value)) for value in changes)


def decode_mask(record):
    """Decode one FiftyOne mask into a (256, 1600) class-id array."""
    encoded = record["ground_truth"]["mask"]["$binary"]["base64"]
    raw = zlib.decompress(base64.b64decode(encoded))
    return np.load(io.BytesIO(raw))


def download_image(filepath, destination):
    """Download one image and recompress it to keep the repository small."""
    temporary_path = str(destination) + ".download"
    urllib.request.urlretrieve(HF_BASE + filepath, temporary_path)
    with Image.open(temporary_path) as image:
        image.convert("RGB").save(destination, "JPEG", quality=JPEG_QUALITY)
    os.remove(temporary_path)


def main():
    random.seed(SEED)
    print("Downloading annotation index (about 25 MB)...")
    with urllib.request.urlopen(SAMPLES_URL) as response:
        samples = json.load(response)["samples"]

    candidates = [
        sample
        for sample in samples
        if sample.get("split") == "train" and sample.get("filepath")
    ]
    random.shuffle(candidates)

    # Pick a quota for every class first, then fill the remainder with clean
    # plates.  Multi-label images are welcome and keep the sample realistic.
    chosen, counts = {}, {1: 0, 2: 0, 3: 0, 4: 0}
    for sample in candidates:
        classes = sample.get("defect_classes", [])
        if not classes or not sample.get("ground_truth"):
            continue
        if all(counts[c] < LIMITS[c] for c in classes if c in LIMITS):
            chosen[sample["image_id"]] = sample
            for c in classes:
                counts[c] += 1
        if all(counts[c] >= LIMITS[c] for c in LIMITS):
            break

    clean = 0
    for sample in candidates:
        if clean >= CLEAN_LIMIT:
            break
        if not sample.get("defect_classes"):
            chosen[sample["image_id"]] = sample
            clean += 1

    selected = list(chosen.values())
    print(f"Selected {len(selected)} images: {counts} + {clean} clean")

    image_dir = os.path.join(OUT_DIR, "train_images")
    os.makedirs(image_dir, exist_ok=True)

    def fetch(sample):
        image_path = os.path.join(image_dir, sample["image_id"])
        if not os.path.exists(image_path):
            download_image(sample["filepath"], image_path)
        return sample

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch, selected))
    print("Images downloaded")

    rows = []
    for sample in selected:
        # Clean plates carry no mask; every class row is then an empty string.
        mask = decode_mask(sample) if sample.get("ground_truth") else None
        for class_id in range(1, 5):
            class_mask = (mask == class_id).astype(np.uint8) if mask is not None else None
            encoded = rle_encode(class_mask) if class_mask is not None and class_mask.any() else ""
            rows.append(
                {
                    "ImageId": sample["image_id"],
                    "ClassId": class_id,
                    "EncodedPixels": encoded,
                }
            )

    csv_path = os.path.join(OUT_DIR, "train.csv")
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"Wrote {csv_path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
