# SteelGuard AI — concepts and design notes

Short, plain-language answers to the questions a reviewer is likely to ask.
Every number quoted here comes from `model/metrics.json` and
`model/threshold_report.json`, produced by real runs on the Severstal data.

---

## 1. Why a CNN?

A steel strip image is a grid of pixels. Defects are local patterns: scratches,
rolled-in scale, patches, edge flaws. A dense network on raw pixels would need to
learn "pixel 12,904 matters" for every possible position and would have millions
of weights.

A convolutional network instead slides small filters across the image, so the
same filter that spots a scratch in the top-left also spots it in the bottom-right.
That gives us two things: **translation tolerance** and **far fewer parameters**.
Max pooling then shrinks the feature map, so deeper layers see larger context
(edges → texture patches → defect-sized structures).

The network here is small on purpose (three conv blocks, 128-neuron head) so it
trains on a CPU in minutes per epoch and stays explainable.

## 2. Why the Severstal dataset?

- It is the reference public dataset for steel surface inspection: 12,568 rolled
  steel strip images, originally 1600 × 256 px, from a real production line.
  The workspace copy is stored at 800 × 128 (same 6.25:1 aspect ratio) to fit
  the disk budget; both versions go through the same 128 × 128 preprocessing.
- It ships **pixel-level annotations**, not just image-level tags. We use those
  masks to derive labels, which is far more trustworthy than filenames or
  folder names.
- It has exactly the four defect categories the project models, plus plenty of
  clean plates — so both the positive and the negative case are real.
- It is well documented and reproducible, which matters for a college
  demonstration: a reviewer can check the same counts.

The bundled counts (verified with `scripts/check_dataset.py`): 6,666 images with
defects, 5,902 clean, 427 images containing more than one class.

## 3. How does RLE decoding work?

`EncodedPixels` is a run-length string of `start length` pairs, e.g.
`1 3 12 5` means "3 pixels starting at position 1, then 5 pixels starting at
position 12".

Two details cause most bugs:

1. **Positions are 1-indexed.** Subtract one before writing to the array.
2. **Runs go down columns first.** The flat array is column-major, so the 2-D
   mask is rebuilt with `reshape(256, 1600, order="F")`, not the default C order.

`steelguard/data.py:decode_rle` does exactly this and validates that every run
stays inside the image. The check that proves it: for the image
`0002cc93b.jpg`, class 1, decoding gives 4,396 defective pixels — the same count
the annotation implies.

## 4. Why is this multi-label classification?

Because the labels are **not mutually exclusive**. One plate can have a class 1
scratch *and* a class 3 patch; 427 images in the dataset do. A single-label model
would have to pick one, throwing away true information.

So each image gets a vector of four independent 0/1 labels, and the network
predicts four independent probabilities. "Multi-label" describes the label
structure, not the number of output neurons.

## 5. How do convolution and pooling work?

**Convolution:** a small kernel (here 3 × 3) slides over the image. At each
position it multiplies the patch by its weights and sums, producing one number.
Repeating that across the image gives a feature map: "how strongly does this
pattern appear here?" The kernel's weights are learned. With 32 filters in layer
1, we get 32 different pattern detectors.

ReLU (`max(0, x)`) after each convolution keeps positive evidence and discards
negative responses, which makes the network non-linear.

**Pooling:** a 2 × 2 max pool keeps the strongest response in each 2 × 2 block.
The map shrinks from 128 → 64 → 32 → 16 px, so each later neuron covers a larger
part of the original image. It also reduces computation and makes the features
slightly position-tolerant.

Shapes through this model: `128×128×3 → 128×128×32 → 64×64×32 → 64×64×64 →
32×32×64 → 32×32×128 → 16×16×128 → Flatten (32,768) → Dense 128 → Dense 4`.

## 6. Why sigmoid and not softmax?

Softmax forces the four outputs to sum to 1, which encodes "exactly one of these
is correct". That is wrong here: an image can have zero defects or three.

Sigmoid applies independently to each output, so each class gets its own
probability in [0, 1]. All four can be near 0 (clean plate) or several can be
high (multi-defect plate). That is the only correct choice for multi-label.

## 7. Why binary cross-entropy?

With four independent sigmoid outputs, each output is a separate yes/no question.
Binary cross-entropy is the standard loss for a yes/no probability:

`loss = -(y·log(p) + (1-y)·log(1-p))`

It punishes confident mistakes hardest, and it is applied per class then
averaged. Categorical cross-entropy would assume the classes compete, which they
do not.

Because defects are rare, the positive term is weighted per class (see §8), so
the loss is *weighted* binary cross-entropy. The architecture is unchanged; only
the loss weighting differs.

## 8. Why does class imbalance affect precision?

The dataset is dominated by clean plates and by class 3. If the model predicts
"no defect" everywhere it is already right most of the time, so a plain loss
gives it little reason to take rare classes seriously.

Two things follow:

- **Recall is easy to buy.** Lower a threshold and you catch more true defects,
  but you also raise false alarms, so **precision falls**.
- **Precision is expensive.** Raising precision means only flagging when the
  model is confident, which necessarily misses some real defects.

At the fixed 0.5 threshold with positive weighting, the model was tuned toward
recall: class 4 recall 0.865 but precision 0.244. That is not a bug, it is the
precision/recall trade-off showing up exactly where the classes are rarest.

## 9. How did threshold tuning improve macro F1?

Macro F1 averages the four per-class F1 scores, so the rare classes count as much
as class 3. A single 0.5 cut-off cannot be right for all four: their score
distributions differ.

`scripts/tune_thresholds.py` sweeps the threshold per class over the validation
predictions and keeps the value with the best F1 for that class:

| Class | 0.5 F1 | Tuned thr | Tuned F1 |
| --- | --- | --- | --- |
| 1 | 0.413 | 0.85 | 0.556 |
| 2 | 0.444 | 0.90 | 0.621 |
| 3 | 0.764 | 0.55 | 0.780 |
| 4 | 0.381 | 0.81 | 0.553 |
| **macro** | **0.501** | — | **0.627** |

No prediction changed; only where we draw the line. To check this is not
overfitting the tuning set, the script also tunes on one half of the validation
images and scores the other half: **0.500 → 0.613**.

**Honest caveat:** the validation split is also used for early stopping, so it is
not a pristine final test. The rigorous setup is a third, untouched test set used
once at the very end. That is the right next step for an academic write-up.

## 10. How does Flask talk to the frontend?

Plain HTTP with JSON. There is no websocket, no build step, no framework.

1. `GET /` — Flask renders `templates/index.html` with Jinja, injecting the saved
   metrics so the model card shows real numbers.
2. The browser sends the image as `multipart/form-data` to `POST /api/analyze`.
3. Flask reads the file, checks the extension, and converts it to a 128 × 128 × 3
   array with **the same function used in training** (`steelguard/preprocess.py`).
4. The CNN returns four probabilities. Each is compared with its tuned threshold
   from `model/thresholds.json`, and Flask returns JSON: per-class percentage,
   threshold, and detected flag, plus the overall verdict.
5. `static/script.js` renders that JSON into the result panel with progress bars.

`POST /api/gradcam` follows the same pattern and returns two base64 PNGs for the
requested class. The frontend never computes anything about the model itself —
it only displays what Flask sends, so there is a single source of truth.

---

## Grad-CAM explainability

`steelguard/gradcam.py` implements Grad-CAM on the existing network — nothing is
retrained or recompiled.

**How it works**

1. Run the image forward, keeping the `conv_3` feature map (32 × 32 × 128).
2. Take the gradient of one class score with respect to that feature map.
3. Average each channel's gradient over space → one importance weight per channel.
4. Weighted-sum the channels, apply ReLU (keep only evidence *for* the class),
   and normalize to 0–1.
5. Resize to the uploaded image, colorize, and blend with a per-pixel alpha
   (maximum 45%) so regions with zero importance keep their original pixels.

**What it shows:** where the network looked when it produced that class score.

**What it does not show:** a defect segmentation mask. Measured on held-out
plates from the 800 × 128 workspace copy, the attention is diffuse: for one
class 3 image the annotated defect covers 4.1% of the strip, yet only ~0.7% of
the heatmap energy lands inside it.
That is a genuine finding about this model at 128 × 128 — the tiny defects are
averaged away by resizing, so the classifier leans on broader surface context.
It is worth saying out loud in a demo rather than overselling the heatmap.

**Class-discriminative check:** heatmaps for different classes on the same image
differ (class 3 vs class 4 correlate at −0.42), with distinct peak locations — so
the map reflects the chosen class, not a generic saliency blob.

**In the UI:** the results panel shows the original and the overlay side by side,
with four tabs to switch which class is explained. A failed explanation returns a
message and never blocks the prediction.

---

## Known limitations (state these plainly)

1. Validation is used for early stopping **and** threshold tuning; no untouched
   test set yet.
2. Images are resized 1600 × 256 → 128 × 128, which destroys fine defect detail.
   This is why recall is high but precision is low for rare classes.
3. Class 2 has only 247 positives in the whole dataset; its metrics are noisy.
4. The model is an image-level multi-label classifier, not a segmenter.
5. Thresholds must be re-tuned after any retraining (`scripts/tune_thresholds.py`).
