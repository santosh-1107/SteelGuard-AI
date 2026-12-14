"""SteelGuard AI - Flask web application.

Run with:
    python app.py

Then open http://127.0.0.1:5000 in a browser.
"""

import json
import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from steelguard import METRICS_PATH, MODEL_PATH
from steelguard.gradcam import explain_prediction
from steelguard.inference import load_model, predict_image
from steelguard.model_store import ensure_model

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
MAX_UPLOAD_BYTES = 12 * 1024 * 1024  # 12 MB
MISSING_MODEL_MESSAGE = (
    "No trained model found at model/steel_defect_model.keras. "
    "Run 'python train.py' first, then reload this page."
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

# The model is loaded once and reused for every request.
_model = None
_model_error = None


def get_model():
    """Load the CNN on first use; keep a readable error if it is missing."""
    global _model, _model_error

    if _model is not None:
        return _model

    # On a host that does not carry the binary, fetch it once before loading.
    path, download_message = ensure_model(MODEL_PATH)
    if download_message:
        print(download_message, flush=True)

    if path is None:
        _model_error = download_message or MISSING_MODEL_MESSAGE
        return None

    try:
        _model = load_model(path)
        _model_error = None
    except Exception as error:  # noqa: BLE001 - show the real reason to the user
        _model_error = f"Could not load the model: {error}"

    return _model


def is_allowed_file(filename):
    """Accept JPG, JPEG, and PNG file names only."""
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def model_available():
    """True when the model is on disk or configured for download at startup."""
    return MODEL_PATH.exists() or bool(os.environ.get("STEELGUARD_MODEL_URL"))


def build_explanation(model, image_bytes, class_id):
    """Grad-CAM for one class, or a readable reason if it cannot be drawn.

    An explanation failure must never break a prediction, so the error is
    captured and surfaced as a message in the results panel.
    """
    try:
        return explain_prediction(model, image_bytes, class_id)
    except Exception as error:  # noqa: BLE001 - keep predictions working
        return {"error": f"Grad-CAM unavailable: {error}"}


def read_metrics():
    """Return the saved training metrics, if training has been run."""
    if not METRICS_PATH.exists():
        return None
    try:
        with METRICS_PATH.open(encoding="utf-8") as file:
            metrics = json.load(file)
    except (OSError, json.JSONDecodeError):
        return None

    # Older runs wrote "test_*" keys; the pipeline now reports on the held-out
    # validation split. Accept both so an existing model still renders.
    for old_key, new_key in (
        ("test_samples", "validation_samples"),
        ("test_loss", "validation_loss"),
        ("test_binary_accuracy", "validation_binary_accuracy"),
    ):
        if new_key not in metrics and old_key in metrics:
            metrics[new_key] = metrics[old_key]
    return metrics


@app.route("/")
def index():
    return render_template(
        "index.html",
        model_ready=model_available(),
        metrics=read_metrics(),
    )


@app.route("/healthz")
def healthz():
    """Health probe for Render and any uptime monitor.

    Always returns 200 so the service is never killed for a recoverable reason,
    but reports the real state: ``healthy`` only when the trained CNN is loaded
    and the tuned thresholds were read from disk.  A missing model or a bad
    installation shows as ``degraded`` with the reason.
    """
    from steelguard.inference import load_thresholds

    model = get_model()
    threshold_config = load_thresholds()
    healthy = model is not None

    return (
        jsonify(
            {
                "status": "healthy" if healthy else "degraded",
                "model_ready": healthy,
                "model_file": MODEL_PATH.name,
                "model_path_present": MODEL_PATH.exists(),
                "model_error": _model_error,
                "thresholds_tuned": bool(threshold_config.get("tuned")),
                "thresholds": {
                    str(class_id): round(float(value), 2)
                    for class_id, value in threshold_config["thresholds"].items()
                },
                "metrics_loaded": read_metrics() is not None,
            }
        ),
        200,
    )


@app.route("/api/status")
def api_status():
    """Small JSON endpoint the dashboard uses to show model readiness."""
    model = get_model()
    return jsonify(
        {
            "model_ready": model is not None,
            "model_file": MODEL_PATH.name,
            "message": _model_error,
            "metrics": read_metrics(),
        }
    )


@app.route("/api/analyze", methods=["POST"])
def analyze():
    """Accept an uploaded image and return the CNN's four class scores."""
    model = get_model()
    if model is None:
        return jsonify({"error": _model_error}), 503

    uploaded_file = request.files.get("image")
    if uploaded_file is None or uploaded_file.filename == "":
        return jsonify({"error": "Choose a steel surface image first."}), 400

    if not is_allowed_file(uploaded_file.filename):
        return (
            jsonify({"error": "Only JPG, JPEG, and PNG images are supported."}),
            400,
        )

    image_bytes = uploaded_file.read()
    if not image_bytes:
        return jsonify({"error": "The uploaded file is empty."}), 400

    try:
        result = predict_image(model, image_bytes)
    except Exception as error:  # noqa: BLE001 - bad image data
        return jsonify({"error": f"Could not read that image: {error}"}), 400

    result["filename"] = uploaded_file.filename

    # Explain the class the model is most confident about.
    top_prediction = max(result["predictions"], key=lambda item: item["probability"])
    result["gradcam"] = build_explanation(
        model, image_bytes, top_prediction["class_id"]
    )
    return jsonify(result)


@app.route("/api/gradcam", methods=["POST"])
def gradcam():
    """Return a Grad-CAM overlay for a class chosen by the user."""
    model = get_model()
    if model is None:
        return jsonify({"error": _model_error}), 503

    uploaded_file = request.files.get("image")
    if uploaded_file is None or uploaded_file.filename == "":
        return jsonify({"error": "Choose a steel surface image first."}), 400
    if not is_allowed_file(uploaded_file.filename):
        return jsonify({"error": "Only JPG, JPEG, and PNG images are supported."}), 400

    try:
        class_id = int(request.form.get("class_id", 1))
    except (TypeError, ValueError):
        return jsonify({"error": "class_id must be 1, 2, 3, or 4."}), 400
    if class_id not in (1, 2, 3, 4):
        return jsonify({"error": "class_id must be 1, 2, 3, or 4."}), 400

    explanation = build_explanation(model, uploaded_file.read(), class_id)
    if "error" in explanation:
        return jsonify(explanation), 400
    return jsonify(explanation)


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({"error": "That image is larger than 12 MB."}), 413


if __name__ == "__main__":
    if not model_available():
        print(MISSING_MODEL_MESSAGE)
    # PORT lets the app run behind a host or preview proxy; 5000 is the default.
    port = int(os.environ.get("PORT", 5000))
    print(f"SteelGuard AI running at http://127.0.0.1:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
else:
    # Gunicorn imports app:app.  Load the CNN at boot when asked, so the first
    # visitor does not wait for TensorFlow and the host can check readiness.
    if os.environ.get("STEELGUARD_WARM_MODEL") == "1":
        print("Warming the SteelGuard CNN at startup...", flush=True)
        _warmup_model = get_model()
        print(
            "Model ready." if _warmup_model is not None else f"Model unavailable: {_model_error}",
            flush=True,
        )
