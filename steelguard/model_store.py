"""Fetch the trained model at startup when it is not shipped in the repo.

The repository commits the 17 MB ``steel_defect_model.keras`` directly, so this
module normally does nothing.  It exists for deployments where binary files are
kept out of Git (or the repository is mirrored without them): set
``STEELGUARD_MODEL_URL`` to a direct download link and the model is fetched once
at startup.

Environment variables
---------------------
``STEELGUARD_MODEL_URL``
    Direct HTTPS URL of a ``.keras`` file.  Left unset by default.
``STEELGUARD_MODEL_SHA256``
    Optional expected SHA-256 of the file, used to reject a corrupted download.

Nothing here changes the architecture, weights, or thresholds; it only places the
already-trained file on disk before Keras loads it.
"""

import hashlib
import os
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_TIMEOUT_SECONDS = 120


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model(model_path, url=None, expected_sha256=None, timeout=DEFAULT_TIMEOUT_SECONDS):
    """Return the model path, downloading it first if it is missing.

    Returns ``(path, message)``.  ``path`` is ``None`` when the file is absent and
    no URL was configured, so the caller can show a readable error instead of
    crashing.  A failed or corrupted download also returns ``None`` with a
    message; the application keeps running and reports it in the UI.
    """
    model_path = Path(model_path)
    url = url if url is not None else os.environ.get("STEELGUARD_MODEL_URL")
    expected_sha256 = (
        expected_sha256
        if expected_sha256 is not None
        else os.environ.get("STEELGUARD_MODEL_SHA256")
    )

    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path, None

    if not url:
        return None, None

    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None

    try:
        request = urllib.request.Request(url, headers={"User-Agent": "SteelGuardAI/1.0"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.status != 200:
                return None, f"Model download failed with HTTP {response.status}."

            with tempfile.NamedTemporaryFile(
                dir=model_path.parent, suffix=".part", delete=False
            ) as handle:
                temporary = Path(handle.name)
                while True:
                    chunk = response.read(1024 * 256)
                    if not chunk:
                        break
                    handle.write(chunk)
    except (urllib.error.URLError, OSError, ValueError) as error:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        return None, f"Model download failed: {error}"

    if temporary.stat().st_size == 0:
        temporary.unlink(missing_ok=True)
        return None, "Model download produced an empty file."

    if expected_sha256:
        actual = _sha256(temporary)
        if actual.lower() != expected_sha256.strip().lower():
            temporary.unlink(missing_ok=True)
            return None, "Downloaded model failed the SHA-256 check."

    temporary.replace(model_path)
    return model_path, "Model downloaded from STEELGUARD_MODEL_URL."
