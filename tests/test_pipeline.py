"""Focused checks for preprocessing, RLE decoding, and the Flask API."""

import io

import numpy as np
from PIL import Image

from steelguard.preprocess import IMAGE_SIZE, load_and_preprocess_image


def make_image_bytes(size=(1600, 256), color=(120, 120, 125)):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="JPEG")
    return buffer.getvalue()


def test_preprocess_shape_and_range():
    pixels = load_and_preprocess_image(io.BytesIO(make_image_bytes()))
    assert pixels.shape == (IMAGE_SIZE[1], IMAGE_SIZE[0], 3)
    assert pixels.dtype == np.float32
    assert 0.0 <= pixels.min() and pixels.max() <= 1.0


def test_rle_round_trip():
    from steelguard.data import decode_rle

    mask = np.zeros((4, 5), dtype=np.uint8)
    mask[1:3, 2] = 1
    pixels = mask.flatten(order="F")
    pixels = np.concatenate([[0], pixels, [0]])
    changes = np.where(pixels[1:] != pixels[:-1])[0] + 1
    changes[1::2] -= changes[::2]
    encoded = " ".join(str(int(v)) for v in changes)
    assert np.array_equal(decode_rle(encoded, 4, 5), mask)


def test_analyze_endpoint_returns_model_output():
    import app as flask_app

    client = flask_app.app.test_client()
    response = client.post(
        "/api/analyze",
        data={"image": (io.BytesIO(make_image_bytes()), "plate.jpg")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200, response.get_json()
    payload = response.get_json()
    assert len(payload["predictions"]) == 4
    for prediction in payload["predictions"]:
        assert 0.0 <= prediction["probability"] <= 1.0
    assert payload["overall"]["label"] in {"Defect Detected", "No Defect"}


def test_analyze_rejects_other_types():
    import app as flask_app

    response = flask_app.app.test_client().post(
        "/api/analyze",
        data={"image": (io.BytesIO(b"not an image"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400


def test_index_page_renders():
    import app as flask_app

    response = flask_app.app.test_client().get("/")
    assert response.status_code == 200
    assert b"SteelGuard" in response.data


def test_missing_model_is_handled_gracefully(monkeypatch, tmp_path):
    import app as flask_app

    monkeypatch.setattr(flask_app, "MODEL_PATH", tmp_path / "missing.keras")
    monkeypatch.setattr(flask_app, "_model", None)
    monkeypatch.setattr(flask_app, "_model_error", None)
    client = flask_app.app.test_client()

    page = client.get("/")
    assert page.status_code == 200
    assert b"python train.py" in page.data

    response = client.post("/api/analyze")
    assert response.status_code == 503
    assert "train.py" in response.get_json()["error"]


def test_tuned_thresholds_are_loaded():
    from steelguard.inference import load_thresholds

    config = load_thresholds()
    assert set(config["thresholds"]) == {1, 2, 3, 4}
    assert all(0.0 < value < 1.0 for value in config["thresholds"].values())


def test_missing_threshold_file_falls_back_to_half(tmp_path):
    from steelguard.inference import load_thresholds

    config = load_thresholds(tmp_path / "absent.json")
    assert config["tuned"] is False
    assert set(config["thresholds"].values()) == {0.5}


def test_predictions_use_supplied_thresholds():
    from steelguard.inference import load_model, predict_image
    from steelguard import MODEL_PATH

    model = load_model(MODEL_PATH)
    strict = {
        "thresholds": {1: 0.99, 2: 0.99, 3: 0.99, 4: 0.99},
        "source": "test",
    }
    result = predict_image(
        model, make_image_bytes(), threshold_config=strict
    )
    assert result["overall"]["defect_detected"] is False
    assert all(item["threshold"] == 0.99 for item in result["predictions"])


def test_gradcam_heatmap_is_normalized_and_spatial():
    import io as _io

    import numpy as np

    from steelguard import MODEL_PATH
    from steelguard.gradcam import compute_heatmap
    from steelguard.inference import load_model
    from steelguard.preprocess import load_and_preprocess_image

    model = load_model(MODEL_PATH)
    pixels = load_and_preprocess_image(_io.BytesIO(make_image_bytes()))
    heatmap = compute_heatmap(model, np.expand_dims(pixels, 0), 2)

    assert heatmap.ndim == 2
    assert heatmap.shape == (32, 32)          # conv_3 feature grid
    assert 0.0 <= float(heatmap.min()) and float(heatmap.max()) <= 1.0
    assert float(heatmap.max()) > 0.0


def test_analyze_response_includes_gradcam_and_keeps_thresholds():
    import base64
    import io as _io

    import app as flask_app
    from steelguard.inference import load_thresholds

    tuned = load_thresholds()["thresholds"]
    response = flask_app.app.test_client().post(
        "/api/analyze",
        data={"image": (_io.BytesIO(make_image_bytes()), "plate.jpg")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    payload = response.get_json()

    # Grad-CAM is attached and decodes to a real PNG.
    gradcam = payload["gradcam"]
    assert "error" not in gradcam
    decoded = base64.b64decode(gradcam["overlay_image"])
    assert decoded.startswith(b"\x89PNG")
    assert gradcam["class_id"] in (1, 2, 3, 4)

    # Thresholds are untouched by the explanation.
    assert payload["thresholds"] == {
        str(class_id): round(float(value), 2) for class_id, value in tuned.items()
    }
    for prediction in payload["predictions"]:
        assert prediction["threshold"] == round(float(tuned[prediction["class_id"]]), 2)


def test_gradcam_endpoint_switches_class_and_validates():
    import io as _io

    import app as flask_app

    client = flask_app.app.test_client()
    ok = client.post(
        "/api/gradcam",
        data={
            "image": (_io.BytesIO(make_image_bytes()), "plate.jpg"),
            "class_id": "4",
        },
        content_type="multipart/form-data",
    )
    assert ok.status_code == 200
    assert ok.get_json()["class_id"] == 4

    bad = client.post(
        "/api/gradcam",
        data={
            "image": (_io.BytesIO(make_image_bytes()), "plate.jpg"),
            "class_id": "9",
        },
        content_type="multipart/form-data",
    )
    assert bad.status_code == 400


def test_healthz_reports_model_and_tuned_thresholds():
    """The Render health probe must prove the real model and thresholds loaded."""
    import app as flask_app

    response = flask_app.app.test_client().get("/healthz")
    assert response.status_code == 200
    payload = response.get_json()

    assert payload["status"] == "healthy"
    assert payload["model_ready"] is True
    assert payload["thresholds_tuned"] is True
    assert set(payload["thresholds"]) == {"1", "2", "3", "4"}
    assert payload["metrics_loaded"] is True


def test_healthz_reports_degraded_without_model(monkeypatch, tmp_path):
    import app as flask_app

    monkeypatch.setattr(flask_app, "MODEL_PATH", tmp_path / "missing.keras")
    monkeypatch.setattr(flask_app, "_model", None)
    monkeypatch.setattr(flask_app, "_model_error", None)
    monkeypatch.delenv("STEELGUARD_MODEL_URL", raising=False)

    payload = flask_app.app.test_client().get("/healthz").get_json()
    assert payload["status"] == "degraded"
    assert payload["model_ready"] is False
    assert payload["model_path_present"] is False


def test_model_is_downloaded_only_when_absent(tmp_path, monkeypatch):
    """The committed model must be used as-is; download is an opt-in fallback."""
    from steelguard.model_store import ensure_model

    target = tmp_path / "steel_defect_model.keras"
    monkeypatch.delenv("STEELGUARD_MODEL_URL", raising=False)

    path, message = ensure_model(target)
    assert path is None and message is None            # nothing to fetch

    target.write_bytes(b"already-here")
    path, message = ensure_model(target)
    assert path == target and message is None          # existing file wins
