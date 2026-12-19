"""Loads and validates the saved ML pipeline once at start-up; exposes advisory scoring."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ml.config import MODELS_DIR
from ml.features import RAW_INPUTS
from ml.model_store import ModelArtifactError, load_model
from ml.predict import KNOWN_PROGRAMMES, score_records


class ModelService:
    def __init__(self, pipeline=None, meta=None, error=None):
        self.pipeline, self.meta, self.error = pipeline, meta or {}, error
        ref = MODELS_DIR / "drift_reference.json"
        self.reference = json.loads(ref.read_text()) if ref.exists() else None

    @classmethod
    def load(cls, logger=None):
        try:
            pipeline, meta = load_model()
            # start-up self-test: a known-valid record must produce finite scores summing to 1
            probe = pd.DataFrame([dict(programme="Information Technology", level=6, semester_1_avg=70,
                                       semester_2_avg=72, attendance=90, registered_modules=10, passed_modules=10,
                                       failed_modules=0, registered_credits=120, earned_credits=120,
                                       core_modules_failed=0, reassessment_modules=0, previous_repeats=0)])
            p = pipeline.predict_proba(probe[RAW_INPUTS])
            if not (np.isfinite(p).all() and abs(p.sum() - 1) < 1e-6):
                raise ModelArtifactError("start-up self-test produced invalid scores")
            if logger:
                logger.info("Model %s v%s loaded and validated (sha256 %s)", meta["algorithm"],
                            meta["model_version"], meta["sha256"][:12])
            return cls(pipeline, meta)
        except (ModelArtifactError, Exception) as e:   # the app still starts, prediction is disabled
            if logger:
                logger.error("Model unavailable: %s", e)
            return cls(error=str(e))

    @property
    def ready(self) -> bool:
        return self.pipeline is not None

    def status(self) -> dict:
        if not self.ready:
            return {"ready": False, "message": f"Model unavailable - predictions disabled: {self.error}"}
        return {"ready": True, "message": f"{self.meta['algorithm']} v{self.meta['model_version']}",
                "version": self.meta["model_version"], "algorithm": self.meta["algorithm"],
                "sha256": self.meta["sha256"]}

    def score(self, record: dict) -> dict:
        if not self.ready:
            raise ModelArtifactError(self.error or "model not loaded")
        row = score_records(self.pipeline, pd.DataFrame([record])[RAW_INPUTS], KNOWN_PROGRAMMES).iloc[0]
        return {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
