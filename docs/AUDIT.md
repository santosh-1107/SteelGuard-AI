# SteelGuard AI — final audit

**Date:** 14 December 2026  
**Scope:** the complete working project, with no architecture or UI redesign.  
**Method:** line-by-line review of the Python, HTML, CSS and JavaScript; execution
of the test suite; real inference on Severstal images; dataset completeness
check; and a browser pass over the dashboard.

## Verdict

The implementation is coherent and works end to end. The CNN architecture,
saved weights, tuned thresholds and frontend layout were preserved. The audit
found **one real rendering bug** (Grad-CAM tinted regions the model never used)
and **several documentation/UI inconsistencies**; all are fixed below. No bug
was found in RLE decoding, label construction, threshold application, or the
prediction path.

## Area-by-area check

| # | Area | Result |
| --- | --- | --- |
| 1 | **CNN architecture and training** | Matches the stated design: three Conv2D + MaxPool blocks (32/64/128 filters), Flatten, Dense 128, Dropout 0.5, Dense 4 sigmoid. 4,288,196 parameters. Trained from scratch with Adam and `WeightedBinaryCrossentropy`; best checkpoint restored by `val_loss`; a compiled-free copy is exported for inference. No pretrained weights. |
| 2 | **Dataset and RLE decoding** | `decode_rle` uses 1-indexed starts and column-major `reshape(256, 1600, order="F")`, validates run bounds, and treats NaN/empty values as an all-zero mask. Round-trip test passes. The documented example (`0002cc93b.jpg`, class 1) decodes to **4,396** defective pixels. Dataset check: **12,568 images referenced, 12,568 on disk, 0 missing**; 6,666 defective, 5,902 clean, 427 multi-label. |
| 3 | **Multi-label classification** | Four independent 0/1 labels and four independent sigmoid outputs. No softmax, no mutual exclusion. Labels are derived from masks, not filenames. 427 images carry more than one class. |
| 4 | **Per-class thresholds** | `steelguard/inference.py` loads `{1: 0.85, 2: 0.90, 3: 0.55, 4: 0.81}` and falls back to 0.5 per class if the file is missing, unreadable, or incomplete. Detection uses each class's own threshold; rounded values are display-only. Grad-CAM does not touch thresholds. |
| 5 | **Flask prediction pipeline** | Lazy model load with a readable failure message; extension and empty-file checks; 12 MB cap with JSON 413; shared preprocessing between training and serving; four probabilities, per-class flags, overall verdict, timing; Grad-CAM failure is caught so a prediction still returns. |
| 6 | **Frontend upload and results** | Drag/drop and browse, client-side type/size checks, preview, remove, busy state, per-class bars, verdict, tuned-threshold footer, class tabs, side-by-side original/overlay. No console errors; mobile layout has no horizontal overflow. |
| 7 | **Grad-CAM** | `conv_3` (32×32×128) feature map, gradients of the chosen sigmoid score, spatial average of gradients, weighted sum, ReLU, normalization, resize, overlay. Read-only: no retraining, recompiling or threshold changes. Class switching and invalid-class rejection are tested. |
| 8 | **Metrics** | `model/metrics.json` and `model/threshold_report.json` match each other and the saved model: 2,514 held-out images, binary accuracy **0.8438**, macro F1 **0.5005** at 0.5, tuned macro F1 **0.6275**, split-half **0.6127**. Nothing is hand-entered in the UI; the dashboard reads the JSON. |
| 9 | **Requirements and install** | `tensorflow-cpu==2.16.1`, `keras==3.5.0`, `numpy==1.26.4` are pinned together because Keras 3.16 breaks the PyDataset used here. `pytest` was missing from the manifest despite the test instructions; added. `scripts/run.sh` now falls back to a project-local `.venv` instead of assuming this workspace's path. |
| 10 | **README and docs** | Corrected several stale statements (below). Added this audit, `PROJECT_GUIDE.md`, a Windows walkthrough, and a demo script. |

## Bugs and inconsistencies fixed

| Severity | Finding | Fix |
| --- | --- | --- |
| **Visual bug** | Grad-CAM blended the colour map at a flat 45%, so pixels with **zero** importance were tinted blue. On a class-3 plate the corner went from RGB `(48,48,48)` to `(26,26,94)`, falsely suggesting attention. | Blend with a per-pixel alpha derived from the heat value. Zero-importance pixels now stay at the original colour (corner is within 2 RGB levels after resampling). |
| Medium | README said every class is flagged at **0.5**, but the app uses tuned per-class thresholds. | Corrected to the tuned values with the 0.5 fallback. |
| Medium | Dashboard metric card labelled the 12,568-image run a **"real sample"**, and the held-out card said only "never trained on". | Now "training set", and "early stopping + tuning" — accurate about how the split is used. |
| Low | Dashboard macro-F1 card did not say it is measured at 0.5, while inference uses tuned thresholds. | Added "at 0.5 threshold". |
| Medium | README claimed the notebook "ships with executed outputs and graphs". It has **zero stored outputs**. | Documented it as a clean executable walkthrough, so nothing can be stale. Added the retraining → re-tune warning. |
| Medium | README notes said the full set was trained from `/tmp/severstal_full`; the actual copy is `/home/ubuntu/datasets/severstal`. | Corrected the path and explained the 800×128 stored copy vs the original 1600×256. |
| Low | README project tree omitted `docs/`, `thresholds.json`, the tuning scripts, and called `metrics.json` "test metrics". | Updated the tree and wording to "held-out validation". |
| Low | `requirements.txt` omitted `pytest` although the README told users to install it separately. | Added `pytest>=8,<9`; test section simplified. |
| Low | `scripts/run.sh` hardcoded `/home/ubuntu/.venvs/steelguard`, so it was not portable to another Linux/macOS machine. | Explicit path → workspace path → project `.venv`, in that order. |
| Low | `AGENTS.md` said the shipped model came from the bundled sample, contradicting the full-set metrics. | Corrected to the full set and recorded the 800×128 storage detail. |
| Low | Replacing the selected file did not revoke the previous object URL; a successful Grad-CAM did not clear an older error; the Analyze button's final state ignored model readiness. | Fixed all three in `static/script.js`. |

## Remaining limitations (not bugs)

1. **No untouched final test set.** The 20% validation split is used for early
   stopping *and* threshold tuning. The split-half check (0.500 → 0.613) is
   evidence the gain is not pure overfitting, but it is not a pristine test.
2. **Thresholds are model-specific.** Retraining without re-running
   `scripts/tune_thresholds.py` leaves stale operating points.
3. **Rare-class precision is low.** At 0.5, classes 1/2/4 have precision
   0.24–0.29; tuned thresholds improve this but trade away recall. Class 2 has
   only 247 positives in the whole dataset.
4. **Resolution loss.** Original strips are 1600×256; the workspace copy is
   800×128; the model sees 128×128. Fine defects are averaged away. This is the
   main reason Grad-CAM attention is diffuse.
5. **Image-level only.** The model says whether a class is present, not where.
   Masks are used only to build labels; Grad-CAM is an attention map, not a
   segmentation mask.
6. **Grad-CAM is coarse.** It comes from a 32×32 grid upsampled to the display
   size. Different classes produce different maps, but the maps are broad.
7. **CPU-only training.** Full-set training needs hours and roughly 2 GB of RAM;
   the 4 GB workspace cannot run two TensorFlow processes safely.
8. **Frontend dependency.** Bootstrap is loaded from a CDN; an offline demo needs
   internet access or a local copy of the CSS.
9. **First request is slower.** The model loads lazily on the first prediction.
10. **No authentication or upload persistence.** This is intentional for a
    local college demo, not a production inspection system.

## Verification performed

| Check | Result |
| --- | --- |
| `python -m pytest tests -q` | **12 passed** (preprocessing, RLE round-trip, API, threshold fallback, threshold preservation, Grad-CAM shape/base64, class switching, invalid class). |
| Real inference, class-3 plate `0007a71bf.jpg` | Class 3 = 0.8657 (detected at 0.55); other classes below threshold. |
| Grad-CAM overlay after fix | On `0007a71bf.jpg` the zero-importance corner stays within 2 RGB levels of the original. On a bright plate with heat near the edge (`03461f8e0.jpg`) the corner still shifts, because bilinear upsampling of the 32×32 grid spreads a little heat into it — noted as a display limitation, not a metric. |
| Dataset check | 12,568 / 12,568 present, 0 missing; counts match `metrics.json`. |
| `scripts/report_metrics.py` | Prints the same 0.8438 / 0.5005 / 0.6275 numbers stored in the JSON files. |
| Live page | `GET /` → **200**, status chip "Model ready"; the model card reads "training set", "early stopping + tuning", "at 0.5 threshold". |
| Live API | `POST /api/analyze` on `012f26693.jpg` → *Defect Detected*, classes 3 (76.0%) and 4 (94.2%) flagged at thresholds 0.85 / 0.90 / 0.55 / 0.81, top-class Grad-CAM attached. `POST /api/gradcam` with class 1 → 200 and a different overlay; class 9 → 400; `.gif` upload → 400. |
| JS syntax | `node --check static/script.js` passes. |
| Browser layout | Checked earlier with a headless browser (upload, tabs, no console errors, no mobile overflow). This sandbox has no browser binary now, so the final pass used HTTP plus numeric PNG checks instead; only metric labels changed in the HTML, no layout CSS. Visual confirmation of the new alpha blend is shown in `artifacts/gradcam-zoom.png`. |
