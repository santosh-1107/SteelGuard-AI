"""Generate notebooks/steelguard_cnn.ipynb.

The notebook is checked in, so this script is only needed when changing it.
Run: python scripts/make_notebook.py
"""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text):
    cells.append(nbf.v4.new_code_cell(text))


md("""# SteelGuard AI — Steel Surface Defect Detection

A **custom CNN built from scratch** (no pretrained weights) that detects four
defect types on rolled steel surfaces, using the
[Severstal Steel Defect Detection](https://www.kaggle.com/c/severstal-steel-defect-detection)
dataset.

Images can contain more than one defect class, so this is **multi-label
classification**: four independent sigmoid outputs.

The notebook uses the same `steelguard` helpers as `train.py` and the Flask app,
so training and inference preprocess images identically.

> `dataset/` ships with a small real Severstal sample. Download the full Kaggle
> data and re-run for production-quality results.""")

md("## 1. Import libraries")
code("""%matplotlib inline
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# Works from the project root or from notebooks/.
PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from PIL import Image
from sklearn.metrics import classification_report

from steelguard import MODEL_PATH
from steelguard.data import (
    CLASS_NAMES, LABEL_COLUMNS, MASK_HEIGHT, MASK_WIDTH, SteelImageDataset,
    build_label_table, compute_class_weights, decode_rle, find_image_path,
    read_train_csv, split_dataframe,
)
from steelguard.model import build_cnn_model
from steelguard.preprocess import load_and_preprocess_image
from steelguard.training import (
    dataset_information, evaluate_model, save_inference_model, save_reports,
    set_random_seed, train_model,
)

# Point the notebook at any dataset folder (the bundled sample by default).
DATASET_DIR = Path(os.environ.get("STEELGUARD_DATASET_DIR", PROJECT_ROOT / "dataset"))
IMAGES_DIR = DATASET_DIR / "train_images"
TRAIN_CSV = DATASET_DIR / "train.csv"

set_random_seed(42)
print("Project root:", PROJECT_ROOT)""")

md("## 2. Load the dataset\n\n`train.csv` has one row per image and class. An empty `EncodedPixels` means that class is absent.")
code("""if not TRAIN_CSV.exists():
    raise FileNotFoundError(
        "dataset/train.csv is missing. Download Severstal from Kaggle and put "
        "train.csv and train_images/ inside the dataset folder."
    )

train_table = read_train_csv(TRAIN_CSV)
print("Annotation rows:", len(train_table))
print("Images:", train_table["ImageId"].nunique())
display(train_table.head(8))""")

md("## 3. Explore sample images")
code("""sample_rows = train_table.drop_duplicates("ImageId").sample(6, random_state=42)
figure, axes = plt.subplots(2, 3, figsize=(15, 5))
for axis, (_, row) in zip(axes.ravel(), sample_rows.iterrows()):
    image = np.asarray(Image.open(find_image_path(IMAGES_DIR, row["ImageId"])).convert("RGB"))
    present = train_table[
        (train_table["ImageId"] == row["ImageId"])
        & train_table["EncodedPixels"].fillna("").str.strip().ne("")
    ]["ClassId"].tolist()
    axis.imshow(image)
    axis.set_title(f"{row['ImageId']} | classes: {present or 'clean'}", fontsize=8)
    axis.axis("off")
figure.suptitle("Real Severstal strips: 1600 x 256 pixels", y=1.02)
plt.tight_layout()
plt.show()""")

md("""## 4. Decode RLE masks

RLE positions are 1-indexed and run **down each column** first, so the mask is
reshaped with `order="F"`.""")
code("""mask_row = train_table[train_table["EncodedPixels"].fillna("").str.strip().ne("")].iloc[0]
mask = decode_rle(mask_row["EncodedPixels"], MASK_HEIGHT, MASK_WIDTH)
print("Image:", mask_row["ImageId"], "| class:", int(mask_row["ClassId"]))
print("Shape:", mask.shape, "| defective pixels:", int(mask.sum()))

image = np.asarray(Image.open(find_image_path(IMAGES_DIR, mask_row["ImageId"])).convert("RGB"))
overlay = image.copy()
overlay[mask.astype(bool)] = (
    0.4 * overlay[mask.astype(bool)] + 0.6 * np.array([255, 64, 64])
).astype(np.uint8)

figure, axes = plt.subplots(1, 2, figsize=(15, 3.5))
axes[0].imshow(image); axes[0].set_title("Steel surface")
axes[1].imshow(overlay); axes[1].set_title("Decoded RLE mask")
for axis in axes: axis.axis("off")
plt.tight_layout(); plt.show()""")

md("## 5. Generate classification labels")
code("""labels = build_label_table(TRAIN_CSV)
labels["defect_count"] = labels[LABEL_COLUMNS].sum(axis=1)
display(labels.head())

for class_id in range(1, 5):
    print(f"Class {class_id}: {int(labels[f'class_{class_id}'].sum())}")
print("Clean:", int((labels["defect_count"] == 0).sum()))
print("Multi-label:", int((labels["defect_count"] > 1).sum()))

figure, axis = plt.subplots(figsize=(8, 3.2))
labels[LABEL_COLUMNS].sum().plot(kind="bar", color="#2563eb", ax=axis)
axis.set_title("Positive labels per defect class")
axis.set_xticklabels(CLASS_NAMES, rotation=0)
plt.tight_layout(); plt.show()""")

md("## 6. Preprocess images\n\nRGB, resized to **128 × 128**, scaled to **0–1**. The same function is used by Flask.")
code("""pixels = load_and_preprocess_image(find_image_path(IMAGES_DIR, labels.iloc[0]["ImageId"]))
print("Shape:", pixels.shape, "| dtype:", pixels.dtype)
print("Range:", float(pixels.min()), "to", float(pixels.max()))
plt.figure(figsize=(3.4, 3.4)); plt.imshow(pixels)
plt.title("Model input 128 x 128 x 3"); plt.axis("off"); plt.show()""")

md("""## 7. Split training and validation data

The labeled images are split **80:20**. The held-out 20% is used for evaluation
and early stopping, so no image is used for both fitting and reporting. The
split is stratified on clean / class-3-only / rarer-defect groups.
""")
code("""train_df, val_df = split_dataframe(labels, validation_size=0.2)
print(f"Train {len(train_df)} | Validation {len(val_df)}")
for name, frame in [("train", train_df), ("validation", val_df)]:
    print(name, frame[LABEL_COLUMNS].sum().astype(int).tolist())

# Defective plates are rare. Weight the positive loss term per class so the
# network cannot win by answering "no defect" everywhere.
positive_weights = compute_class_weights(train_df)
print("Positive class weights:", positive_weights)""")

md("## 8. Define the CNN architecture")
code("""model = build_cnn_model()
print("Built from scratch — no pretrained weights.")""")

md("## 9. Display the model summary")
code("""model.summary()""")

md("## 10. Train the CNN\n\nAdam + binary crossentropy, up to 15 epochs, early stopping on validation loss. CPU is fine.")
code("""model, history = train_model(
    train_df, val_df, IMAGES_DIR, epochs=15, batch_size=32, model_path=MODEL_PATH,
    verbose=0, positive_weights=list(positive_weights.values()),
)
print("Epochs completed:", len(history.history["loss"]))
print("Best validation loss:", round(min(history.history["val_loss"]), 4))""")

md("## 11. Plot training and validation accuracy")
code("""epochs = range(1, len(history.history["loss"]) + 1)
plt.figure(figsize=(8, 3.8))
plt.plot(epochs, history.history["binary_accuracy"], "o-", label="Training accuracy")
plt.plot(epochs, history.history["val_binary_accuracy"], "o-", label="Validation accuracy")
plt.title("Training vs validation accuracy"); plt.xlabel("Epoch")
plt.ylabel("Binary accuracy"); plt.ylim(0, 1.02); plt.grid(alpha=0.3); plt.legend()
plt.tight_layout(); plt.show()""")

md("## 12. Plot training and validation loss")
code("""plt.figure(figsize=(8, 3.8))
plt.plot(epochs, history.history["loss"], "o-", label="Training loss")
plt.plot(epochs, history.history["val_loss"], "o-", label="Validation loss")
plt.title("Training vs validation loss"); plt.xlabel("Epoch")
plt.ylabel("Binary crossentropy"); plt.grid(alpha=0.3); plt.legend()
plt.tight_layout(); plt.show()""")

md("""## 13. Evaluate the model

Every held-out validation image is scored here. These numbers are real model
outputs and are the same ones the dashboard displays.
""")
code("""metrics = evaluate_model(model, val_df, IMAGES_DIR)
metrics["class_weights"] = positive_weights
metrics["dataset"] = dataset_information(labels, train_df, val_df)
metrics["epochs_trained"] = len(history.history["loss"])
metrics["trained_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
metrics["model_name"] = "SteelGuard CNN"
metrics["model_file"] = MODEL_PATH.name

display(pd.DataFrame([
    ("Validation images", metrics["validation_samples"]),
    ("Validation loss", metrics["validation_loss"]),
    ("Validation binary accuracy", metrics["validation_binary_accuracy"]),
    ("Exact-match accuracy", metrics["exact_match_accuracy"]),
    ("Macro F1", metrics["macro_f1"]),
], columns=["Metric", "Value"]))
display(pd.DataFrame(metrics["per_class"]).T)""")

md("## 14. Generate the classification report")
code("""validation_dataset = SteelImageDataset(val_df, IMAGES_DIR, batch_size=32, shuffle=False)
probabilities = model.predict(validation_dataset, verbose=0)
true_labels = val_df[LABEL_COLUMNS].to_numpy(dtype=int)
print(classification_report(
    true_labels, (probabilities >= 0.5).astype(int),
    target_names=CLASS_NAMES, zero_division=0,
))""")

md("## 15. Predictions on held-out validation images")
code("""rng = np.random.default_rng(7)
sample = val_df.iloc[rng.choice(len(val_df), size=6, replace=False)]
sample_images = np.stack([
    load_and_preprocess_image(find_image_path(IMAGES_DIR, image_id))
    for image_id in sample["ImageId"]
])
sample_probabilities = model.predict(sample_images, verbose=0)

figure, axes = plt.subplots(2, 3, figsize=(14, 5.5))
for axis, (_, row), scores in zip(axes.ravel(), sample.iterrows(), sample_probabilities):
    axis.imshow(load_and_preprocess_image(find_image_path(IMAGES_DIR, row["ImageId"])))
    truth = [c for c in range(1, 5) if row[f"class_{c}"] == 1] or ["clean"]
    predicted = [c for c in range(1, 5) if scores[c - 1] >= 0.5] or ["clean"]
    axis.set_title(
        f"truth={truth} pred={predicted}\\n"
        + " ".join(f"c{c}={scores[c - 1]:.2f}" for c in range(1, 5)),
        fontsize=8,
    )
    axis.axis("off")
figure.suptitle("CNN predictions on held-out validation images", y=1.02)
plt.tight_layout(); plt.show()""")

md("## 16. Save the trained model\n\nSame artifacts as `train.py`: `.keras` model, metrics, history, and dashboard plots.")
code("""save_inference_model(model, MODEL_PATH)
save_reports(history, metrics, images_dir=PROJECT_ROOT / "static" / "images")

for path in [MODEL_PATH, PROJECT_ROOT / "model/metrics.json",
             PROJECT_ROOT / "static/images/training_accuracy.png"]:
    print(("OK     " if path.exists() else "MISSING"), path)
print("\\nStart the dashboard with: python app.py")""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}
output = Path(__file__).resolve().parent.parent / "notebooks" / "steelguard_cnn.ipynb"
output.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, str(output))
print("Wrote", output)
