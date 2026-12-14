# SteelGuard AI

**AI-powered steel surface defect detection** with a custom convolutional neural
network. Upload a photo of a steel strip, and SteelGuard AI scores four defect
classes and gives an overall verdict.

The CNN is built **from scratch** with TensorFlow/Keras — no pretrained model —
and trained on the
[Severstal Steel Defect Detection](https://www.kaggle.com/c/severstal-steel-defect-detection)
dataset.

![SteelGuard AI dashboard](static/images/dashboard_preview.png)

## What it does

- Drag-and-drop **JPG / JPEG / PNG** upload with a live preview.
- Resizes every image to **128 × 128** and scales pixel values to **0–1** — the
  exact same function (`steelguard/preprocess.py`) is used in training and in the
  Flask app, so there is no train/serve mismatch.
- Returns a probability for **all four defect classes**, marks each class as
  *Defect detected* / *No defect* using the **tuned per-class thresholds**
  (0.85 / 0.90 / 0.55 / 0.81, with a 0.5 fallback), and shows the overall result
  plus progress bars.
- Shows real training information: architecture, dataset sizes, validation
  metrics, the accuracy / loss curves, and precision-recall curves.
- **Grad-CAM explainability:** the results panel shows the uploaded image next to
  a heatmap of where the CNN looked for a chosen class, with tabs to switch
  between the four classes.
- Handles a missing model or dataset gracefully with clear on-screen messages.

## Project structure

```
SteelGuard-AI/
├── dataset/
│   ├── train_images/          # Severstal steel strip images
│   └── train.csv              # image-level annotations (RLE masks)
├── notebooks/
│   └── steelguard_cnn.ipynb   # full 16-step walkthrough, executable
├── model/
│   ├── steel_defect_model.keras
│   ├── metrics.json           # real held-out validation metrics
│   ├── thresholds.json        # tuned per-class decision thresholds
│   ├── threshold_report.json  # before/after tuning + split-half check
│   ├── validation_probabilities.npz
│   └── training_history.json
├── static/
│   ├── style.css
│   ├── script.js
│   └── images/                # training + precision-recall curves
├── steelguard/                # shared Python package
│   ├── data.py                # CSV loading, RLE decode, labels, splits
│   ├── model.py               # the custom CNN
│   ├── preprocess.py          # shared 128x128 preprocessing
│   ├── training.py            # fit / evaluate / reports
│   ├── inference.py           # prediction helper for Flask
│   └── gradcam.py             # Grad-CAM heatmaps and overlays
├── templates/
│   └── index.html             # Bootstrap dashboard
├── scripts/
│   ├── download_severstal.py  # fetch the public mirror data
│   ├── check_dataset.py       # completeness check
│   ├── tune_thresholds.py     # per-class threshold search
│   ├── report_metrics.py      # print the saved metrics
│   ├── build_sample_dataset.py
│   ├── make_notebook.py
│   └── run.sh                 # Linux/macOS launcher
├── docs/
│   ├── EXPLAINERS.md          # concept-by-concept reviewer notes
│   ├── PROJECT_GUIDE.md       # architecture, workflow, Windows, demo script
│   └── AUDIT.md               # final audit findings
├── tests/
│   └── test_pipeline.py
├── artifacts/                 # screenshots from the browser check
├── app.py                     # Flask app
├── train.py                   # training entry point
├── requirements.txt
└── README.md
```

## Technologies

Python 3.11 · TensorFlow 2.16 / Keras 3 · NumPy · pandas · scikit-learn ·
Matplotlib · Pillow · Flask · HTML/CSS/JavaScript · Bootstrap 5.

## Using the complete Severstal dataset

`scripts/download_severstal.py` downloads **all 12,568** official training images
and builds `train.csv` from the original masks — there is no image limit:

```bash
python scripts/download_severstal.py --output /home/ubuntu/datasets/severstal  # 800x128, ~230 MB
python scripts/download_severstal.py --full-resolution                          # 1600x256, ~6 GB
```

In this workspace the complete set is kept at
`/home/ubuntu/datasets/severstal` — outside the temporary `/tmp` area and
outside the saved project folder (which is capped at 2,000 files). It survives
normal workspace restores, and `scripts/download_severstal.py` resumes
instantly because it skips files that already exist. Verify it any time:

```bash
python scripts/check_dataset.py --dataset-dir /home/ubuntu/datasets/severstal
```

Then train on it:

```bash
python train.py --dataset-dir /path/with/space
```

This workspace caps a project at 2,000 files, so the full image set is not
committed; `dataset/` keeps the 429-image sample. On your own machine the normal
Kaggle layout in `dataset/` is picked up automatically by `python train.py`.

### Reported metrics (complete held-out validation set)

| Metric | Value |
| --- | --- |
| Validation images | 2,514 (20% of 12,568) |
| Binary accuracy | 84.4% |
| Macro F1 | 0.500 |
| Exact-match accuracy | 50.4% |

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| 1 | 0.269 | 0.886 | 0.413 | 184 |
| 2 | 0.293 | 0.920 | 0.444 | 50 |
| 3 | 0.681 | 0.869 | 0.764 | 1,030 |
| 4 | 0.244 | 0.865 | 0.381 | 156 |

Print the same table at any time with `python scripts/report_metrics.py`.

## Explainability (Grad-CAM)

Every prediction also returns a Grad-CAM overlay for the most confident class,
and `POST /api/gradcam` can redraw it for any class the user picks. The heatmap
comes from gradients of the class score with respect to the `conv_3` feature map —
the architecture and the saved thresholds are untouched.

```bash
# covered by the test suite
python -m pytest tests -q
```

One honest note: at 128 × 128 the attention is broad rather than tightly pinned
to the annotated pixel mask, because tiny defects are averaged away by the resize.
`docs/EXPLAINERS.md` explains this and the rest of the design decisions.

![Grad-CAM overlay in the results panel](artifacts/gradcam-panel.png)

## Threshold tuning

A flat 0.5 cut-off treats four very different classes identically. The tuning
script scores the complete validation split once, draws precision-recall curves
per class, and picks the threshold with the best F1 for each class:

```bash
python scripts/tune_thresholds.py --dataset-dir /home/ubuntu/datasets/severstal
```

It writes:

- `model/thresholds.json` — the tuned thresholds, read by Flask at prediction time
- `model/threshold_report.json` — before/after precision, recall, F1, and the
  split-half check
- `static/images/precision_recall.png` — the PR curves with both operating points

| Class | 0.5 P / R / F1 | Tuned thr | Tuned P / R / F1 |
| --- | --- | --- | --- |
| 1 | 0.269 / 0.886 / 0.413 | 0.85 | 0.557 / 0.554 / 0.555 |
| 2 | 0.292 / 0.920 / 0.444 | 0.90 | 0.545 / 0.720 / 0.620 |
| 3 | 0.681 / 0.868 / 0.763 | 0.55 | 0.745 / 0.818 / 0.780 |
| 4 | 0.244 / 0.865 / 0.380 | 0.81 | 0.490 / 0.634 / 0.553 |
| **macro** | **0.501** | — | **0.627** |

![Precision-recall curves with tuned operating points](static/images/precision_recall.png)

The thresholds were tuned on the same 2,514 images used for early stopping, so
the script also does a split-half check: tune on half, score the other half. That
gives **0.500 → 0.613**, i.e. the gain is not just fitting the tuning set. If you
retrain the model, re-run `tune_thresholds.py`.

## Dataset

The committed `dataset/` folder holds a **small real sample** of the Severstal
dataset (429 images with real per-class RLE masks) so the project runs out of the
box. The shipped model, however, was trained on **all 12,568 official training
images** — see "Using the complete Severstal dataset" below.

| Measure | Value |
| --- | --- |
| Official training images | 12,568 |
| Images with annotations | 6,666 |
| Clean plates | 5,902 |
| Class 1 / 2 / 3 / 4 | 897 / 247 / 5,150 / 801 |
| Multi-label images | 427 | `scripts/build_sample_dataset.py` recreates it from the public
FiftyOne export of the competition data.

For a production model, download the full competition data:

1. Create a Kaggle account and open
   <https://www.kaggle.com/c/severstal-steel-defect-detection/data>.
2. Download `train.csv` and the `train_images/` archive (about 6 GB).
3. Replace the bundled files so the layout is:

```
dataset/
├── train.csv
└── train_images/
    ├── 0002cc93b.jpg
    └── ...
```

`train.csv` has one row per image and class:

| ImageId | ClassId | EncodedPixels |
| --- | --- | --- |
| 0002cc93b.jpg | 1 | 1 3 12 5 … |
| 0002cc93b.jpg | 2 | *(empty — class absent)* |

## Installation (Windows)

Install Python 3.11 from <https://www.python.org/downloads/> and tick
**“Add python.exe to PATH”** during setup. Then open Command Prompt in the
project folder:

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

macOS / Linux use the same commands with `source .venv/bin/activate` and
`python` instead of `.venv\Scripts\activate`.

`tensorflow-cpu` keeps the install usable on machines without a GPU. If you have
a supported NVIDIA GPU you can replace it with `tensorflow==2.16.1`.

## Training the model

```bat
python train.py
```

Useful options:

```bat
python train.py --epochs 15 --batch-size 32 --patience 4
python train.py --dataset-dir dataset --model-path model\steel_defect_model.keras
```

What training does:

1. Reads `dataset/train.csv` and decodes the RLE masks.
2. Creates four 0/1 labels per image (multi-label classification).
3. Splits the data **80% train / 20% validation**, stratified on clean and
   rare-defect groups so every class is represented in both sets. The held-out
   20% is used for early stopping and for all reported metrics.
4. Loads images on demand at 128 × 128 × 3, normalized to 0–1.
5. Weights the positive term of the loss per class (negatives/positives) so the
   rare defect classes are not ignored. The CNN architecture is unchanged.
6. Trains with Adam, weighted binary crossentropy, binary accuracy, up to 15
   epochs, with early stopping (patience 4) on validation loss.
7. Evaluates the complete held-out validation set and writes the **real** numbers to
   `model/metrics.json`, the curve data to `model/training_history.json`, the
   plots to `static/images/`, and the model to
   `model/steel_defect_model.keras`.

The architecture:

| Stage | Layer |
| --- | --- |
| Input | 128 × 128 × 3 |
| 1 | Conv2D 32 (3×3, ReLU) → MaxPooling2D |
| 2 | Conv2D 64 (3×3, ReLU) → MaxPooling2D |
| 3 | Conv2D 128 (3×3, ReLU) → MaxPooling2D |
| 4 | Flatten → Dense 128 (ReLU) → Dropout 0.5 |
| Output | Dense 4 (sigmoid) |

CPU training works. On the bundled sample an epoch takes a few seconds.

The notebook `notebooks/steelguard_cnn.ipynb` walks through the same pipeline
step by step (imports → dataset → masks → labels → preprocessing → split →
model → summary → training → plots → evaluation → classification report →
sample predictions → saving). It is a clean, executable walkthrough with no
stored outputs, so nothing in it can go stale. Re-run it with:

```bat
jupyter notebook notebooks\steelguard_cnn.ipynb
```

Re-running the notebook retrains the network and overwrites the files in
`model/` and `static/images/`, so the dashboard numbers always match the model
on disk after a run. It does **not** re-tune the thresholds; run
`python scripts/tune_thresholds.py` afterwards. To train on the full set, point
it at the dataset folder first (PowerShell:
`$env:STEELGUARD_DATASET_DIR="D:\severstal"`). Give the kernel about 2 GB of RAM;
if it is killed, close the Flask server first or run `train.py` instead.

## Running the application

```bat
python app.py
```

On Linux/macOS `bash scripts/run.sh` does the same and creates the virtual
environment on first use. Open <http://127.0.0.1:5000>, drop in a steel image, and press
**Analyze image**. Set the `PORT` environment variable to use a different port.

If the model file is missing the app still starts and tells you to run
`python train.py`; the Analyze button stays disabled instead of showing fake
results.

### Tests

```bat
python -m pytest tests -q
```

`pytest` is included in `requirements.txt`. The suite covers preprocessing, RLE
round-tripping, the prediction API, tuned-threshold fallback, Grad-CAM
shape/payloads, the `/healthz` probe, and the optional model download.

## Deployment

The repository is ready to deploy: `render.yaml`, a `Procfile`, Gunicorn, and a
`/healthz` probe are included, and the trained model and thresholds are
committed so the deployed app makes real predictions.

```bash
# reproduce the production command locally
pip install -r requirements.txt
STEELGUARD_WARM_MODEL=1 gunicorn app:app --bind 0.0.0.0:8000 --workers 1 --threads 4 --timeout 180
```

Then check <http://127.0.0.1:8000/healthz>.

| Setting | Value |
| --- | --- |
| Build command | `pip install -r requirements.txt` |
| Start command | `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 180` |
| Health check path | `/healthz` |
| Model | Committed, 17 MB — no download needed at boot |

**Memory:** TensorFlow plus the model uses about 510 MB idle and 550 MB while
serving a Grad-CAM request. Render's Free and $7 (both 512 MB) instances are
killed on load, so `render.yaml` requests the `1c-2g` instance (2 GB, $25/mo).
Any host with at least 1 GB works.

Full instructions, including the GitHub push, optional model hosting, and
troubleshooting: **[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)**.

### Links

- **GitHub:** <https://github.com/santosh-1107/SteelGuard-AI>
- **Live app:** `https://<your-service>.onrender.com` — add this after the first
  Render deploy (Render assigns the hostname).

## Documentation

`docs/EXPLAINERS.md` answers the questions you are likely to be asked in a demo:
why a CNN, why Severstal, how RLE decoding works, why multi-label, how convolution
and pooling work, why sigmoid instead of softmax, why binary cross-entropy, why
class imbalance hurts precision, how threshold tuning raised macro F1, and how
Flask talks to the frontend.

`docs/PROJECT_GUIDE.md` is the presentation companion: full architecture, a plain
explanation of the CNN, end-to-end workflow, limitations, Windows setup, and a
timed demonstration sequence. `docs/AUDIT.md` records the final code audit and
the inconsistencies that were corrected.

## Notes and limits

- The committed `model/` files come from a run on the **complete official
  training set** (12,568 images, 11 epochs, 80:20 split): 84.4% validation
  binary accuracy, 0.500 macro F1 on 2,514 held-out images. Positive class
  weighting raises recall (classes 1–4: 0.87–0.92) at the cost of precision on
  the rare classes, which is the expected trade-off at a fixed 0.5 threshold.
- `dataset/` holds a 429-image real sample (original 1600 × 256) because this
  workspace caps a project at 2,000 files. The metrics and graphs in the
  dashboard come from the complete set at `/home/ubuntu/datasets/severstal`.
  That copy is stored at 800 × 128 to fit the disk budget; the original
  competition images are 1600 × 256. Both are resized to 128 × 128 by the shared
  preprocessing function.
- This is an image-level multi-label classifier. It answers “does this plate
  contain class N?”, not “where is the defect?”. Segmentation masks are used only
  to build labels.
- Severstal strips are about 6.25:1, so resizing to a square 128 × 128 compresses
  them heavily. That keeps CPU training fast and follows the specified
  architecture.

## License

Code is provided for educational use. The Severstal dataset is subject to the
competition rules on Kaggle.
