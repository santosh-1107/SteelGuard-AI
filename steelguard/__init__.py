"""Shared code for the SteelGuard AI steel-defect detector.

The package keeps the training pipeline and the Flask application in sync:
both call :func:`steelguard.preprocess.load_and_preprocess_image` before
touching the CNN.
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def _resolve(environment_variable, default_path):
    """Allow a host to relocate a file via an environment variable."""
    override = os.environ.get(environment_variable)
    return Path(override) if override else default_path


# A host with a persistent disk can point these somewhere durable; by default
# they stay inside the project so a plain `python app.py` just works.
MODEL_PATH = _resolve(
    "STEELGUARD_MODEL_PATH", PROJECT_ROOT / "model" / "steel_defect_model.keras"
)
METRICS_PATH = _resolve(
    "STEELGUARD_METRICS_PATH", PROJECT_ROOT / "model" / "metrics.json"
)
HISTORY_PATH = _resolve(
    "STEELGUARD_HISTORY_PATH", PROJECT_ROOT / "model" / "training_history.json"
)
