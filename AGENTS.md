# Project notes

freecode reads this file before every change. Add anything it should always remember about this project.

## SteelGuard AI notes
- Python env lives outside the saved tree: /home/ubuntu/.venvs/steelguard (see scripts/run.sh).
- Model + metrics are real outputs of train.py on the full Severstal set; do not hand-edit numbers.
- Pin keras==3.5.0 with tensorflow-cpu==2.16.1; Keras 3.16 breaks PyDataset with numpy 1.26.
- Shared preprocessing must stay in steelguard/preprocess.py so training and Flask agree.
- Full Severstal set: 12,568 official training images. Workspace limits are 2,000 files / ~2 GB, so the complete set is too large to commit. It lives at /home/ubuntu/datasets/severstal (not /tmp, not the project) and is passed via `--dataset-dir` / STEELGUARD_DATASET_DIR. Verify with scripts/check_dataset.py. scripts/download_severstal.py fetches all of it; dataset/ holds a 429-image real sample.
- Split is 80:20 train/validation (no separate test). Class imbalance handled by per-class positive loss weights in WeightedBinaryCrossentropy (architecture unchanged).
- Tuned per-class thresholds live in model/thresholds.json (0.85/0.90/0.55/0.81), loaded by steelguard/inference.py with a 0.5 fallback. Macro F1 0.5005 -> 0.6275; split-half check 0.5001 -> 0.6127. Re-run scripts/tune_thresholds.py after retraining.
- Shipped model/metrics are from the FULL set: 12,568 images, 80:20, 11 epochs, binary acc 0.8438, macro F1 0.5005 on 2,514 held-out images. Regenerate the table with scripts/report_metrics.py.
- Grad-CAM lives in steelguard/gradcam.py (last conv = conv_3, 32x32). It runs the Sequential layers manually inside a GradientTape; wrapping the loaded model in a Functional Model returned None gradients under Keras 3.5. `/api/analyze` attaches the top-class map; `/api/gradcam` redraws for a chosen class. Thresholds and architecture untouched.
- docs/EXPLAINERS.md is the reviewer-facing write-up (CNN, RLE, multi-label, sigmoid vs softmax, BCE, imbalance, threshold tuning, Flask flow, Grad-CAM limits). Keep it in sync with real metrics.
- docs/PROJECT_GUIDE.md holds the architecture explanation, workflow, Windows setup, limitations, demo script, and audit record. docs/AUDIT.md records the final findings.
- The workspace copy of the full set is stored at 800x128 (original 1600x256) to fit disk; preprocessing still resizes to 128x128. Say this plainly in docs.
- Grad-CAM overlay uses per-pixel alpha so zero-importance areas stay unchanged; don't revert to a flat 45% blend.
