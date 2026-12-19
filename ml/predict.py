"""Validation + advisory scoring shared by the notebook and the web application.

A record is scored ONLY when every mandatory original input is present and academically valid.
Otherwise the result is NOT_SCORED with explicit reasons: missing official values are never
imputed at inference time. Scores are model outputs, not calibrated probabilities and not decisions.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .features import CLASSES, NUMERIC_INPUTS, RAW_INPUTS, FeatureEngineer

KNOWN_PROGRAMMES = ["Civil Engineering", "Electrical Engineering", "Information Technology",
                    "Mechanical Engineering", "Software Engineering"]
COUNT_FIELDS = ["registered_modules", "passed_modules", "failed_modules", "registered_credits",
                "earned_credits", "core_modules_failed", "reassessment_modules", "previous_repeats"]
LOW_CONFIDENCE = 0.60
ACTIONS = {
    "PROMOTED": "Advisory only: Registrar verifies marks and regulations before confirming",
    "REPEAT": "Advisory only: Registrar/academic board review required before any decision",
    "REVIEW": "Advisory only: refer case to Registrar for manual academic review",
}


def _num(v):
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "invalid"
    return None if math.isnan(f) else ("invalid" if math.isinf(f) else f)


def validate_record(rec: dict, programmes=KNOWN_PROGRAMMES) -> list[str]:
    """Return a list of human-readable reasons why the record must NOT be scored (empty = valid)."""
    errs = []
    prog = rec.get("programme")
    if prog is None or str(prog).strip() == "":
        errs.append("programme is missing")
    elif prog not in programmes:
        errs.append(f"programme '{prog}' is not in the trained schema")
    v = {}
    for f in NUMERIC_INPUTS:
        x = _num(rec.get(f))
        if x is None:
            errs.append(f"{f} is missing (official value required; never imputed)")
        elif x == "invalid":
            errs.append(f"{f} is not a valid number")
        else:
            v[f] = x
    if errs:
        return errs
    if v["level"] not in (5, 6, 7):
        errs.append("level must be 5, 6 or 7")
    for f in ("semester_1_avg", "semester_2_avg", "attendance"):
        if not 0 <= v[f] <= 100:
            errs.append(f"{f} must be within 0-100")
    for f in COUNT_FIELDS:
        if v[f] < 0 or v[f] != int(v[f]):
            errs.append(f"{f} must be a non-negative whole number")
    if v["registered_modules"] <= 0 or v["registered_credits"] <= 0:
        errs.append("registered modules/credits must be greater than zero")
    if v["passed_modules"] + v["failed_modules"] != v["registered_modules"]:
        errs.append("passed + failed modules must equal registered modules")
    if v["earned_credits"] > v["registered_credits"]:
        errs.append("earned credits cannot exceed registered credits")
    if v["core_modules_failed"] > v["failed_modules"]:
        errs.append("core modules failed cannot exceed failed modules")
    if v["reassessment_modules"] > v["registered_modules"]:
        errs.append("reassessment modules cannot exceed registered modules")
    return errs


def score_records(pipeline, records: pd.DataFrame, programmes=KNOWN_PROGRAMMES) -> pd.DataFrame:
    """Return one row per input with all original inputs, engineered features, status,
    reasons, predicted historical label, per-class scores and the recommended review action."""
    records = records.reset_index(drop=True)
    out = records.copy()
    reasons = [validate_record(r, programmes) for r in records.to_dict("records")]
    valid = np.array([not r for r in reasons])
    out["status"] = np.where(valid, "SCORED", "NOT_SCORED")
    out["reason"] = ["; ".join(r) if r else "all mandatory inputs present and valid" for r in reasons]
    eng_cols = ["annual_avg_calc", "semester_change", "min_semester_avg", "pass_rate", "credit_completion_rate",
                "failed_core_share", "reassessment_rate", "attendance_risk", "has_previous_repeat"]
    for c in eng_cols + ["predicted_label", *[f"score_{k}" for k in CLASSES], "action"]:
        out[c] = None
    if valid.any():
        X = records.loc[valid, RAW_INPUTS].copy()
        eng = FeatureEngineer().transform(X)
        Xt = pipeline.named_steps["prep"].transform(X)
        assert np.isfinite(np.asarray(Xt, float)).all(), "non-finite model inputs"
        proba = pipeline.predict_proba(X)
        pred = np.asarray(pipeline.classes_)[proba.argmax(1)]
        idx = np.where(valid)[0]
        for c in eng_cols:
            out.loc[idx, c] = eng[c].round(3).values
        out.loc[idx, "predicted_label"] = pred
        for j, k in enumerate(pipeline.classes_):
            out.loc[idx, f"score_{k}"] = proba[:, j].round(3)
        out.loc[idx, "action"] = [ACTIONS[p] + ("; LOW CONFIDENCE (top score < 0.60)" if s < LOW_CONFIDENCE else "")
                                  for p, s in zip(pred, proba.max(1))]
    out.loc[~valid, "action"] = "Blocked: authorised staff must correct the source record before scoring"
    return out
