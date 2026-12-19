"""Save/load the fitted pipeline safely.

joblib/pickle files can execute code when loaded, so a model is ONLY loaded when:
  1. it lives inside the project's trusted models/ directory,
  2. a metadata JSON exists next to it, and
  3. the file's SHA-256 matches the hash recorded in the metadata at export time.
The metadata also carries the feature schema, which is validated before any prediction.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import sklearn

from .config import METADATA_PATH, MODEL_PATH, MODELS_DIR
from .features import CLASSES, RAW_INPUTS

METADATA_SCHEMA = 1


class ModelArtifactError(RuntimeError):
    """Raised with a meaningful message when the model artifact cannot be trusted/used."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def save_model(pipeline, metadata: dict, model_path: Path = MODEL_PATH, meta_path: Path = METADATA_PATH) -> dict:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path, compress=3)
    meta = dict(metadata)
    meta.update(metadata_schema=METADATA_SCHEMA, artifact=model_path.name, sha256=sha256(model_path),
                sklearn_version=sklearn.__version__, feature_schema=RAW_INPUTS, classes=CLASSES)
    meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return meta


def load_model(model_path: Path = MODEL_PATH, meta_path: Path = METADATA_PATH):
    """Return (pipeline, metadata) or raise ModelArtifactError."""
    model_path, meta_path = Path(model_path).resolve(), Path(meta_path).resolve()
    if MODELS_DIR.resolve() not in model_path.parents:
        raise ModelArtifactError(f"Refusing to load a model outside the trusted folder {MODELS_DIR}")
    if not model_path.exists():
        raise ModelArtifactError(f"Model artifact missing: {model_path.name}. Run scripts/train_export.py")
    if not meta_path.exists():
        raise ModelArtifactError(f"Model metadata missing: {meta_path.name}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("metadata_schema") != METADATA_SCHEMA:
        raise ModelArtifactError("Unsupported model metadata schema version")
    if meta.get("sha256") != sha256(model_path):
        raise ModelArtifactError("Model file hash does not match metadata: untrusted or modified artifact")
    if meta.get("feature_schema") != RAW_INPUTS:
        raise ModelArtifactError(f"Feature schema mismatch: model expects {meta.get('feature_schema')}, "
                                 f"application provides {RAW_INPUTS}")
    if meta.get("sklearn_version") != sklearn.__version__:
        raise ModelArtifactError(f"scikit-learn version mismatch (model {meta.get('sklearn_version')}, "
                                 f"runtime {sklearn.__version__}); retrain or align requirements")
    pipeline = joblib.load(model_path)
    if list(getattr(pipeline, "classes_", [])) != meta.get("classes"):
        raise ModelArtifactError("Model classes do not match metadata")
    return pipeline, meta
