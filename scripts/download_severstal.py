"""Download the complete Severstal training set from the public FiftyOne mirror.

The Kaggle archive is about 6 GB and needs a Kaggle account.  This script gets
the same 12,568 training images and their real per-class mask annotations from
the public FiftyOne export on Hugging Face, and writes the standard competition
layout:

    dataset/train_images/*.jpg
    dataset/train.csv   (ImageId, ClassId, EncodedPixels)
    dataset/dataset_info.json

There is no image limit by default: every valid training image is used.
Annotations are converted straight from the original masks, so the RLE strings
match the official Kaggle labels.

By default images are re-encoded as 800 x 128 JPEGs so the complete set fits in
a small workspace.  Use ``--full-resolution`` to keep the original 1600 x 256
pixels (about 6 GB).

Usage:
    python scripts/download_severstal.py                 # complete set, 800x128
    python scripts/download_severstal.py --full-resolution
    python scripts/download_severstal.py --limit 500     # small subset
"""

import argparse
import base64
import concurrent.futures
import io
import json
import os
import shutil
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

MIRROR = (
    "https://huggingface.co/datasets/Voxel51/severstal_steel_defects/resolve/main/"
)
ANNOTATION_URL = MIRROR + "samples.json"
OUTPUT_DIR = Path("dataset")
MASK_HEIGHT, MASK_WIDTH = 256, 1600
STORAGE_HEIGHT, STORAGE_WIDTH = 128, 800


def rle_encode(mask):
    """Encode a binary mask as a Severstal run-length string (column-major)."""
    pixels = mask.flatten(order="F")
    pixels = np.concatenate([[0], pixels, [0]])
    changes = np.where(pixels[1:] != pixels[:-1])[0] + 1
    changes[1::2] -= changes[::2]
    return " ".join(str(int(value)) for value in changes)


def decode_mask(sample):
    """Return the class-id mask array for one annotated image."""
    encoded = sample["ground_truth"]["mask"]["$binary"]["base64"]
    raw = zlib.decompress(base64.b64decode(encoded))
    return np.load(io.BytesIO(raw))


def download_and_store(task):
    """Fetch one image and re-encode it; returns (image_id, ok)."""
    sample, image_dir, full_resolution, quality, retries = task
    image_id = sample["image_id"]
    destination = image_dir / image_id
    if destination.exists():
        return image_id, True

    for attempt in range(retries):
        temporary = image_dir / f".{image_id}.part"
        try:
            request = urllib.request.Request(MIRROR + sample["filepath"])
            with urllib.request.urlopen(request, timeout=45) as response, open(
                temporary, "wb"
            ) as file:
                shutil.copyfileobj(response, file)
            with Image.open(temporary) as image:
                image = image.convert("RGB")
                if not full_resolution:
                    image = image.resize(
                        (STORAGE_WIDTH, STORAGE_HEIGHT), Image.Resampling.LANCZOS
                    )
                image.save(destination, "JPEG", quality=quality)
            temporary.unlink(missing_ok=True)
            return image_id, True
        except urllib.error.HTTPError as error:
            Path(temporary).unlink(missing_ok=True)
            if attempt == retries - 1:
                return image_id, False
            # 429 means the mirror asked us to slow down; back off politely.
            wait = 20 * (attempt + 1) if error.code == 429 else 2 * (attempt + 1)
            time.sleep(wait)
        except Exception:  # noqa: BLE001 - retry transient network errors
            Path(temporary).unlink(missing_ok=True)
            if attempt == retries - 1:
                return image_id, False
            time.sleep(2 * (attempt + 1))
    return image_id, False


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Download the complete Severstal steel defect dataset."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Only download N images (0 = every image, the default)",
    )
    parser.add_argument(
        "--full-resolution",
        action="store_true",
        help="Keep the original 1600 x 256 pixels (about 6 GB)",
    )
    parser.add_argument(
        "--quality", type=int, default=82, help="JPEG quality (default 82)"
    )
    parser.add_argument(
        "--workers", type=int, default=6, help="Parallel downloads (default 6)"
    )
    parser.add_argument(
        "--output", default=str(OUTPUT_DIR), help="Dataset folder"
    )
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    output_dir = Path(arguments.output)
    image_dir = output_dir / "train_images"
    image_dir.mkdir(parents=True, exist_ok=True)

    print("Reading the annotation index from the public mirror...")
    with urllib.request.urlopen(ANNOTATION_URL) as response:
        samples = json.load(response)["samples"]

    # Every official training image, annotated or clean.  A clean image has no
    # mask; its annotations are not missing, there is simply nothing to mark.
    training = [sample for sample in samples if sample.get("split") == "train"]
    if arguments.limit:
        training = training[: arguments.limit]

    print(f"Official training images in the index: {len(training)}")
    print(
        f"Storing {'1600 x 256 originals' if arguments.full_resolution else '800 x 128 re-encoded JPEGs'}"
    )

    tasks = [
        (sample, image_dir, arguments.full_resolution, arguments.quality, 6)
        for sample in training
    ]
    downloaded, failed = [], []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=arguments.workers
    ) as pool:
        for index, (image_id, ok) in enumerate(pool.map(download_and_store, tasks), 1):
            (downloaded if ok else failed).append(image_id)
            if index % 1000 == 0:
                print(f"  {index}/{len(tasks)} images", flush=True)

    print(f"Downloaded {len(downloaded)}, failed {len(failed)}")
    if failed:
        print("Failed image ids (not included in train.csv):", failed[:10])

    ok_ids = set(downloaded)
    rows = []
    for sample in training:
        image_id = sample["image_id"]
        if image_id not in ok_ids:
            continue
        mask = decode_mask(sample) if sample.get("ground_truth") else None
        for class_id in range(1, 5):
            class_mask = (
                (mask == class_id).astype(np.uint8) if mask is not None else None
            )
            pixels = (
                rle_encode(class_mask)
                if class_mask is not None and class_mask.any()
                else ""
            )
            rows.append(
                {
                    "ImageId": image_id,
                    "ClassId": class_id,
                    "EncodedPixels": pixels,
                }
            )

    csv_path = output_dir / "train.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"Wrote {csv_path} ({len(rows)} rows, {len(ok_ids)} images)")

    information = {
        "source": "Severstal Steel Defect Detection (Kaggle) via FiftyOne mirror",
        "official_training_images": len(training),
        "images_with_annotations": sum(1 for s in training if s.get("ground_truth")),
        "images_stored": len(ok_ids),
        "original_size": [MASK_WIDTH, MASK_HEIGHT],
        "stored_size": (
            [MASK_WIDTH, MASK_HEIGHT]
            if arguments.full_resolution
            else [STORAGE_WIDTH, STORAGE_HEIGHT]
        ),
        "reencoded_jpeg_quality": arguments.quality,
        "limit_applied": arguments.limit or None,
        "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (output_dir / "dataset_info.json").write_text(json.dumps(information, indent=2))
    print(json.dumps(information, indent=2))


if __name__ == "__main__":
    main()
