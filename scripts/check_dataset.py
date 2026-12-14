"""Verify that a Severstal dataset folder is complete and usable.

Run it before training, or after the workspace is restored, to confirm the full
image set is still there:

    python scripts/check_dataset.py --dataset-dir /home/ubuntu/datasets/severstal

Exit code is 0 when every image referenced by train.csv is present.
"""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def hash_list(names):
    digest = hashlib.sha256()
    for name in sorted(names):
        digest.update(name.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()[:16]


def inspect_dataset(dataset_dir):
    dataset_dir = Path(dataset_dir)
    csv_path = dataset_dir / "train.csv"
    image_dir = dataset_dir / "train_images"
    if not csv_path.exists():
        raise SystemExit(f"Missing {csv_path}")
    if not image_dir.is_dir():
        raise SystemExit(f"Missing {image_dir}")

    table = pd.read_csv(csv_path)
    referenced = set(table["ImageId"].astype(str))
    on_disk = {path.name for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES}
    missing = referenced - on_disk
    positive = table[
        table["EncodedPixels"].fillna("").astype(str).str.strip().ne("")
    ]

    counts = {
        str(class_id): int(positive[positive["ClassId"] == class_id]["ImageId"].nunique())
        for class_id in range(1, 5)
    }
    return {
        "dataset_dir": str(dataset_dir.resolve()),
        "train_csv": str(csv_path),
        "csv_rows": int(len(table)),
        "images_referenced": len(referenced),
        "images_on_disk": len(on_disk),
        "missing_images": len(missing),
        "clean_images": len(referenced) - int(positive["ImageId"].nunique()),
        "images_per_class": counts,
        "multi_label_images": int(
            positive.groupby("ImageId")["ClassId"].nunique().gt(1).sum()
        ),
        "image_list_hash": hash_list(on_disk),
        "train_csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest()[:16],
    }


def main():
    parser = argparse.ArgumentParser(description="Check a Severstal dataset folder.")
    parser.add_argument("--dataset-dir", default="dataset")
    parser.add_argument(
        "--write-manifest",
        action="store_true",
        help="Save a completeness summary to dataset/manifest.json",
    )
    arguments = parser.parse_args()

    summary = inspect_dataset(arguments.dataset_dir)
    print(json.dumps(summary, indent=2))

    if arguments.write_manifest:
        manifest_path = Path(arguments.dataset_dir) / "dataset_manifest.json"
        manifest_path.write_text(json.dumps(summary, indent=2))
        print(f"Wrote {manifest_path}")

    if summary["missing_images"]:
        raise SystemExit(
            f"Incomplete: {summary['missing_images']} referenced images are absent. "
            "Re-run scripts/download_severstal.py (it skips files that already exist)."
        )
    print("Dataset is complete.")


if __name__ == "__main__":
    main()
