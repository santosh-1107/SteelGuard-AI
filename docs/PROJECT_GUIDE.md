# SteelGuard AI — project guide

This is the presentation companion to the code: architecture, a plain-language
explanation of the CNN, the complete workflow, limitations, Windows setup, and a
demo sequence. All numbers come from the files in `model/`; none are estimated.

---

## 1. What the project is

SteelGuard AI is a local web application that looks at a photograph of a rolled
steel strip and answers four independent yes/no questions:

1. Is there a class 1 defect?
2. Is there a class 2 defect?
3. Is there a class 3 defect?
4. Is there a class 4 defect?

It returns a probability for each class, applies a tuned decision threshold per
class, and shows an overall verdict. A Grad-CAM panel then shows which regions
of the image pushed the network toward a chosen class.

The classifier is a small convolutional neural network written from scratch in
TensorFlow/Keras. No pretrained weights are used.

---

## 2. Complete architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│ Browser                                                              │
│  templates/index.html + static/script.js + static/style.css          │
│  upload · preview · result bars · Grad-CAM tabs · model card         │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ multipart/form-data / JSON
┌───────────────────────────────▼──────────────────────────────────────┐
│ Flask — app.py                                                       │
│  GET  /              render dashboard + metrics.json                 │
│  GET  /api/status    model readiness + metrics                       │
│  POST /api/analyze   validate upload → predict → top-class Grad-CAM  │
│  POST /api/gradcam   redraw explanation for a chosen class           │
└───────────────┬──────────────────────────────────┬───────────────────┘
                │                                  │
┌───────────────▼─────────────────┐  ┌─────────────▼───────────────────┐
│ steelguard/inference.py         │  │ steelguard/gradcam.py           │
│  load model once                │  │  conv_3 feature map             │
│  load per-class thresholds      │  │  gradients of class score       │
│  predict four probabilities     │  │  heatmap + overlay PNG          │
└───────────────┬─────────────────┘  └─────────────┬───────────────────┘
                │                                  │
                └──────────────┬───────────────────┘
                               │
┌──────────────────────────────▼───────────────────────────────────────┐
│ steelguard/preprocess.py — the one preprocessing function            │
│  open image → RGB → resize 128×128 (bilinear) → float32 / 255        │
└──────────────────────────────┬───────────────────────────────────────┘
                               │
┌──────────────────────────────▼───────────────────────────────────────┐
│ steelguard/model.py — steelguard_cnn                                 │
│  Conv32 → Pool → Conv64 → Pool → Conv128 → Pool → Flatten            │
│  → Dense128 → Dropout0.5 → Dense4 sigmoid                            │
└──────────────────────────────┬───────────────────────────────────────┘
                               │ weights + metrics
┌──────────────────────────────▼───────────────────────────────────────┐
│ Training and evaluation                                              │
│  steelguard/data.py       CSV, RLE masks, labels, 80:20 split        │
│  steelguard/training.py   fit, evaluate, save model, plots, JSON     │
│  train.py                 command-line entry point                   │
│  scripts/tune_thresholds.py  per-class F1 search + PR curves         │
└──────────────────────────────────────────────────────────────────────┘
```

### Layer responsibilities

| Layer | Files | Responsibility |
| --- | --- | --- |
| Data | `steelguard/data.py` | Read `train.csv`, decode RLE masks, build four 0/1 labels per image, stratify the 80:20 split, compute positive loss weights, serve batches through `SteelImageDataset`. |
| Preprocessing | `steelguard/preprocess.py` | Single source of truth for image size, RGB conversion, resizing and 0–1 scaling. Training and Flask both call it. |
| Model | `steelguard/model.py` | Define the CNN exactly as specified and the custom weighted binary cross-entropy. |
| Training | `steelguard/training.py`, `train.py` | Fit with early stopping, save the best weights, evaluate the held-out split, write metrics/history/plots. |
| Inference | `steelguard/inference.py` | Load the `.keras` model, load tuned thresholds, return JSON-friendly predictions. |
| Explainability | `steelguard/gradcam.py` | Compute a class-specific heatmap from `conv_3`, colorize it, blend it with the original image, return base64 PNGs. |
| Web | `app.py`, `templates/`, `static/` | Upload validation, API routes, result rendering, Grad-CAM tabs, model card. |
| Evidence | `model/*.json`, `static/images/*.png` | Real metrics, threshold report, training curves, precision-recall curves. |

### Model shape and size

| Layer | Output shape | Parameters |
| --- | --- | --- |
| Input | 128 × 128 × 3 | 0 |
| `conv_1` 3×3, 32 filters, ReLU | 128 × 128 × 32 | 896 |
| `pool_1` 2×2 | 64 × 64 × 32 | 0 |
| `conv_2` 3×3, 64 filters, ReLU | 64 × 64 × 64 | 18,496 |
| `pool_2` 2×2 | 32 × 32 × 64 | 0 |
| `conv_3` 3×3, 128 filters, ReLU | 32 × 32 × 128 | 73,856 |
| `pool_3` 2×2 | 16 × 16 × 128 | 0 |
| `flatten` | 32,768 | 0 |
| `dense_features` 128, ReLU | 128 | 4,194,432 |
| `dropout` 0.5 | 128 | 0 |
| `defect_probabilities` 4, sigmoid | 4 | 516 |
| **Total** | | **4,288,196** |

---

## 3. The CNN in plain language

Imagine four inspectors looking at the same steel strip.

- The first inspector only notices **simple edges and scratches**.
- The second combines those edges into **textures and small patches**.
- The third combines patches into **defect-sized shapes**.
- A final decision layer weighs all the evidence and sets **four independent
  confidence dials**, one per defect class.

That is roughly what the three convolution blocks and the dense head do.

### Convolution

A convolution is a small learned filter — here 3 × 3 pixels — slid across the
image. At every position it multiplies the local patch by its weights and sums
the result. One filter produces one feature map: "how strongly does this pattern
appear here?" The first layer has 32 filters, so it learns 32 pattern detectors.
The same filter is reused everywhere, which is why a scratch in the top-left and
the same scratch in the bottom-right are recognized by the same detector.

ReLU (`max(0, x)`) keeps positive evidence and throws away negative responses.
That non-linearity is what lets stacked layers learn more than a single linear
filter.

### Pooling

A 2 × 2 max pool keeps the strongest response in each 2 × 2 block. The map
shrinks 128 → 64 → 32 → 16, so a neuron deeper in the network covers a larger
part of the original image. Pooling reduces computation and makes the features
slightly tolerant to exact position.

### From feature maps to a decision

`Flatten` turns the final 16 × 16 × 128 feature map into 32,768 numbers. The
Dense layer of 128 neurons learns combinations of those features. Dropout 0.5
randomly switches off half of them during training, which discourages the model
from relying on one fragile cue. The last Dense layer has four neurons with a
sigmoid activation, so each output is a separate probability between 0 and 1.

### Why sigmoid, not softmax

Softmax forces the four outputs to sum to 1, which would mean "exactly one of
these classes is correct." A plate can be clean, have one defect, or have three.
Sigmoid treats each class as its own yes/no question, which matches the labels.

### How it learns

For each image the loss compares four predicted probabilities with four 0/1
labels. Because clean plates dominate, the positive term of each class is
multiplied by a weight:

`weight = negatives / positives` (capped at 20)

Class 3 is common, so its weight is small (1.44); class 2 is rare, so its weight
is 20. This stops the network from scoring well by saying "no defect" everywhere.
The architecture is unchanged; only the loss weighting and the decision
thresholds change.

Backpropagation computes how each weight contributed to the loss, and Adam
nudges the weights in the direction that reduces it. Early stopping watches
validation loss and restores the best epoch.

### Where the thresholds fit

The sigmoid outputs are scores, not decisions. A threshold turns a score into a
flag. A single 0.5 cut-off is not equally good for four imbalanced classes, so
the project tunes one threshold per class on the validation split:

| Class | Threshold |
| --- | --- |
| 1 | 0.85 |
| 2 | 0.90 |
| 3 | 0.55 |
| 4 | 0.81 |

If `model/thresholds.json` is missing or invalid, the app falls back to 0.5.

---

## 4. Complete workflow

### Step 1 — Get the data

The official Severstal training set has 12,568 images. Two options:

- **Kaggle:** download `train.csv` and `train_images/` (about 6 GB) and place
  them in `dataset/`.
- **Public mirror:** `python scripts/download_severstal.py --output dataset_full`
  downloads the same images and rebuilds `train.csv` from the masks. The default
  stores 800 × 128 JPEGs to save space; `--full-resolution` keeps 1600 × 256.

The workspace copy is at `/home/ubuntu/datasets/severstal` (12,568 images,
0 missing). The committed `dataset/` folder is a 429-image real sample so the
project runs immediately.

### Step 2 — Build labels

`steelguard/data.py` groups `train.csv` by `ImageId`. Each row is one class and
one RLE mask. A class is labeled 1 only if the decoded mask contains at least one
defective pixel. Images on disk that are not listed in the CSV are clean plates,
so they are added with four zero labels.

Result: one row per image and a four-value 0/1 label vector.

### Step 3 — Split

The labeled images are split **80% train / 20% validation**, stratified into
`clean`, `class_3_only`, and `other_defect` groups. The validation split is used
for early stopping and for all reported metrics. There is no separate untouched
test set yet — state that plainly.

### Step 4 — Compute class weights

`compute_class_weights` turns the training split's class counts into positive
loss weights. The weights are printed during training and stored in
`model/metrics.json`.

### Step 5 — Train

```bash
python train.py
```

or, for the full set:

```bash
python train.py --dataset-dir /home/ubuntu/datasets/severstal
```

The script:

1. loads and splits the data,
2. builds the CNN,
3. trains with weighted BCE and Adam,
4. stops early on `val_loss` (patience 4),
5. restores the best weights,
6. evaluates the complete held-out split,
7. writes `model/steel_defect_model.keras`, `model/metrics.json`,
   `model/training_history.json`, and the training plots.

The shipped run: 11 epochs, **0.8438 binary accuracy**, **0.5005 macro F1** at
0.5 on **2,514** held-out images.

### Step 6 — Tune thresholds

```bash
python scripts/tune_thresholds.py --dataset-dir /home/ubuntu/datasets/severstal
```

It predicts the validation split once, builds precision-recall curves, picks the
threshold with the best F1 for each class, runs a split-half check, and writes
`model/thresholds.json`, `model/threshold_report.json`, and
`static/images/precision_recall.png`.

Result: macro F1 **0.5005 → 0.6275**; split-half check **0.5001 → 0.6127**.

**If you retrain, re-run this script.** Old thresholds belong to the old model.

### Step 7 — Serve

```bash
python app.py
```

Open <http://127.0.0.1:5000>. The model loads on the first prediction and is
reused. The dashboard reads the saved metrics, so it never displays invented
numbers.

### Step 8 — Predict and explain

1. The browser sends the image to `POST /api/analyze`.
2. Flask validates the extension, size and contents.
3. `load_and_preprocess_image` converts it to 128 × 128 × 3 and scales to 0–1.
4. The model returns four probabilities.
5. Each probability is compared with its tuned threshold.
6. Flask returns per-class scores, thresholds, flags, the overall verdict and a
   Grad-CAM overlay for the most confident class.
7. The frontend renders the bars, verdict and the original/overlay pair.
8. Clicking a class tab calls `POST /api/gradcam` and redraws the map for that
   class.

### Step 9 — Report

```bash
python scripts/report_metrics.py
```

This prints the saved metrics and the before/after threshold table. The same
numbers appear in the dashboard model card.

---

## 5. Running from scratch on Windows

### 5.1 Install Python

Install **Python 3.11** from <https://www.python.org/downloads/> and tick
**"Add python.exe to PATH"** during setup. Confirm in a new Command Prompt:

```bat
python --version
```

### 5.2 Create the environment

Open Command Prompt in the project folder (the folder containing `app.py`):

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

PowerShell alternative:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks the activation script, either use Command Prompt or run:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

The install downloads TensorFlow CPU (a few hundred MB), so the first install
needs internet and a few minutes.

### 5.3 Run the app immediately

The trained model is included, so training is **not** required to demo the app:

```bat
python app.py
```

Open <http://127.0.0.1:5000>. The status chip should say **Model ready**.

### 5.4 Run the tests

```bat
python -m pytest tests -q
```

Expected: `12 passed`.

### 5.5 Retrain on the bundled sample

```bat
python train.py
python scripts/tune_thresholds.py
python app.py
```

The bundled sample is 429 images, so this is quick and is the right choice for a
first end-to-end check. It overwrites the shipped model and metrics; re-run the
tuning script afterwards.

### 5.6 Train on the full dataset

Download the Kaggle data and arrange it like this:

```
D:\severstal\
├── train.csv
└── train_images\
    ├── 0002cc93b.jpg
    └── ...
```

Then:

```bat
python train.py --dataset-dir D:\severstal --epochs 15 --batch-size 32
python scripts/tune_thresholds.py --dataset-dir D:\severstal
python app.py
```

Use a folder with at least 6 GB free for the original images. CPU training takes
hours; keep the machine plugged in and close other memory-heavy applications.

### 5.7 Run the notebook

```bat
python -m jupyter notebook notebooks\steelguard_cnn.ipynb
```

The notebook uses the bundled sample by default. For the full set, set the
environment variable before launching Jupyter:

```powershell
$env:STEELGUARD_DATASET_DIR="D:\severstal"
python -m jupyter notebook notebooks\steelguard_cnn.ipynb
```

The notebook is a clean, executable walkthrough with no stored outputs. It
retrains the model but does **not** tune thresholds; run the tuning script after
it.

### 5.8 Troubleshooting

| Symptom | Fix |
| --- | --- |
| `python` is not recognized | Reinstall Python with "Add to PATH", or use `py -3.11`. |
| TensorFlow import or Keras serialization error | Do not upgrade Keras independently. `pip install -r requirements.txt` installs the pinned compatible versions. |
| `No trained model found` | Run `python train.py`, or confirm `model/steel_defect_model.keras` exists. |
| Training is killed for memory | Close the Flask app and browsers, reduce `--batch-size` to 16, or use the sample dataset. |
| Port 5000 already in use | `set PORT=5001` then `python app.py` (Command Prompt), or `$env:PORT=5001` in PowerShell. |
| App loads but styles look plain | Bootstrap is loaded from a CDN; connect to the internet for the demo. |
| Upload rejected | Only JPG/JPEG/PNG up to 12 MB. |
| `dataset/train.csv` missing | Use the bundled sample or download the Kaggle files into `dataset/`. |

---

## 6. Demonstration sequence (about 8–10 minutes)

The expected scores below were measured with the shipped model on the bundled
sample images. If you retrain, the exact numbers will change.

| Image | Ground truth | Class 1 | Class 2 | Class 3 | Class 4 | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| `00894274f.jpg` | clean | 0.0% | 0.0% | 6.0% | 0.0% | No Defect |
| `03461f8e0.jpg` | class 3 | 5.9% | 0.9% | **98.9%** | 2.7% | Defect Detected (3) |
| `012f26693.jpg` | class 3 + 4 | 0.1% | 0.0% | **76.0%** | **94.2%** | Defect Detected (3, 4) |
| `0603c2340.jpg` | class 1 | **98.7%** | 0.1% | 25.3% | 0.3% | Defect Detected (1) |

Bold values are above that class's tuned threshold.

`artifacts/gradcam-zoom.png` shows the original next to the fixed overlay for
`03461f8e0.jpg` (class 3), zoomed 2× on a 400 × 128 crop so the heat pattern is
visible. Use it as a backup if the live demo cannot be projected.

### Before the demo

- Open a terminal in the project folder.
- Activate the environment: `.venv\Scripts\activate`.
- Start the app: `python app.py`.
- Open <http://127.0.0.1:5000>.
- Have these files ready in `dataset/train_images/`:
  - `00894274f.jpg` — clean
  - `03461f8e0.jpg` — class 3
  - `012f26693.jpg` — classes 3 and 4
  - `0603c2340.jpg` — class 1 (optional)
- Keep `docs/EXPLAINERS.md` open for Q&A.

### Minute 0–1: frame the problem

Say:

> Steel surface inspection is a multi-label problem: a strip can have zero, one,
> or several defect types. SteelGuard scores four Severstal defect classes and
> shows the evidence behind the score.

Point at the model card:

- 12,568 images, 80:20 split, 2,514 held-out.
- Binary accuracy **84.4%**.
- Macro F1 **0.500 at 0.5**; **0.627 after per-class threshold tuning**.
- The CNN is built from scratch; no pretrained backbone.

### Minute 1–3: clean plate

Upload `00894274f.jpg` and press **Analyze image**.

Expected: all four scores below their thresholds; overall **No Defect**. The
highest score is class 3 at about **6.0%**, well below its 0.55 threshold.

Say:

> A clean plate is not "probability zero"; it is four low scores. The verdict is
> "No Defect" only because every score is below its own threshold.

### Minute 3–5: class 3 defect

Upload `03461f8e0.jpg`.

Expected: class 3 ≈ **98.9%**, above its 0.55 threshold; classes 1, 2 and 4 below
their thresholds. Overall **Defect Detected**, one class flagged.

Say:

> Class 3 is the most common defect, so its tuned threshold is lower (0.55).
> Classes 1, 2 and 4 need stronger evidence (0.85, 0.90, 0.81) because they are
> rarer and the model produced more false positives for them at 0.5.

### Minute 5–7: Grad-CAM

The panel already shows the top class. Point out:

- Original and overlay side by side.
- Four class tabs; click **Class 1** and **Class 4** to show the map changes.
- The caption says "Selected: Class N" and the note says this is an attention
  map, not a segmentation mask.

Say:

> Grad-CAM takes the gradient of one class score with respect to the `conv_3`
> feature map, averages it per channel, and highlights the regions that pushed
> that score up. Warmer means more contribution. It does not claim the defect is
> exactly there.

Then give the honest finding:

> Measured against the ground-truth mask, the attention is diffuse: on one class
> 3 plate the defect covers about 4% of the strip, but only a small fraction of
> the heatmap energy lands inside it. At 128 × 128 the fine defects are partly
> averaged away. The map is class-discriminative, but not a localization model.

This is a stronger answer than pretending the heatmap is a mask.

### Minute 7–8: multi-label plate

Upload `012f26693.jpg`.

Expected: class 3 ≈ **76.0%** and class 4 ≈ **94.2%**, both above their
thresholds; two classes flagged. Overall **Defect Detected**.

Say:

> This is why the output is four sigmoids, not one softmax. The plate genuinely
> contains two classes, and the model can report both.

Optional class 1 example: `0603c2340.jpg` gives class 1 ≈ **98.7%**, with class 3
at 25.3% — below its 0.55 threshold.

### Minute 8–9: what the numbers mean

Show the precision-recall figure in the model card.

- At 0.5, rare classes have high recall but low precision (many false alarms).
- Tuned thresholds trade some recall for precision and raise macro F1 from
  0.500 to 0.627.
- The split-half check (0.500 → 0.613) shows the gain survives scoring on images
  that were not used to pick the thresholds.

### Minute 9–10: limitations and close

State these without hedging:

1. No untouched final test set; validation is used for early stopping and tuning.
2. The model is image-level, not a segmenter.
3. 1600 × 256 → 128 × 128 loses fine detail.
4. Class 2 has only 247 positives, so its numbers are noisy.
5. Thresholds must be re-tuned after retraining.

Close with:

> The deliverable is a working, inspectable pipeline: real labels from RLE masks,
> a from-scratch CNN, honest held-out metrics, tuned operating points, and an
> explanation panel that shows both what the model learned and where it is
> limited.

### Likely questions and short answers

| Question | Answer |
| --- | --- |
| Why not use a pretrained model? | The brief requires a CNN built from scratch; it also keeps the parameter count and explanation manageable. |
| Why resize to 128 × 128? | CPU training speed and the specified architecture. The cost is lost fine detail, which shows up in rare-class precision and diffuse Grad-CAM. |
| Why four sigmoids? | The labels are independent; a plate can have several defects or none. Softmax would force one class. |
| Why weighted loss? | Clean plates dominate; without positive weights the model minimizes loss by predicting "no defect" everywhere. |
| Why not one threshold? | The four classes have different score distributions and different costs. Tuning per class raises macro F1. |
| Is 0.627 macro F1 good? | It is honest for a small from-scratch CNN at 128 × 128. The rare classes remain hard; report precision and recall, not just accuracy. |
| Is the heatmap a defect mask? | No. It is a coarse attention map from a 32 × 32 feature grid. |
| Why is validation not a test set? | It is used for early stopping and threshold tuning. A separate untouched split is the correct next step. |

---

## 7. Limitations to state plainly

1. **No untouched test set.** The 20% validation split is used for early stopping
   and threshold tuning. The split-half check helps but is not a final test.
2. **Thresholds are tied to the model.** Retraining requires re-running
   `scripts/tune_thresholds.py`.
3. **Rare-class precision is low.** At 0.5, classes 1/2/4 have precision around
   0.24–0.29. Tuned thresholds improve the balance but do not make the problem
   easy.
4. **Resolution loss.** Original strips are 1600 × 256; the workspace copy is
   800 × 128; the model sees 128 × 128. Fine defects are partly averaged away.
5. **Image-level only.** The model answers "is class N present?", not "where is
   it?". Masks are used only to build labels.
6. **Grad-CAM is coarse.** It comes from a 32 × 32 grid upsampled to display
   size. It is class-specific but broad, and it is not a segmentation mask.
7. **Class 2 is rare.** Only 247 positives in 12,568 images; its metrics are
   noisy.
8. **CPU training is slow.** Full-set training takes hours and about 2 GB of RAM.
   The 4 GB workspace cannot run two TensorFlow processes safely.
9. **The demo needs internet for Bootstrap.** The page uses the Bootstrap CDN.
10. **Local demo, not production.** No authentication, no upload persistence, no
    inspection-line integration.

---

## 8. Numbers and where they come from

| Number | Source |
| --- | --- |
| 12,568 images / 6,666 defective / 5,902 clean / 427 multi-label | `scripts/check_dataset.py`, `model/metrics.json` |
| 2,514 validation images | `model/metrics.json` |
| Binary accuracy 0.8438 | `model/metrics.json` |
| Macro F1 0.5005 at 0.5 | `model/metrics.json` |
| Per-class precision/recall/F1 | `model/metrics.json` |
| Tuned thresholds 0.85 / 0.90 / 0.55 / 0.81 | `model/thresholds.json` |
| Tuned macro F1 0.6275 | `model/threshold_report.json` |
| Split-half 0.5001 → 0.6127 | `model/threshold_report.json` |
| 11 epochs | `model/metrics.json` |
| 4,288,196 parameters | `build_cnn_model().count_params()` |

The dashboard reads these JSON files at render time. `scripts/report_metrics.py`
prints the same values, so the report, the model card and the saved evidence
stay consistent.
