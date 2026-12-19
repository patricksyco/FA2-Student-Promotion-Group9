"""Feature schema, fold-safe imputation and feature engineering transformers.

All transformers are fitted inside the sklearn Pipeline, so in cross-validation they only ever
see the training fold (no train/test leakage). The same fitted Pipeline is saved with joblib
and reused unchanged by the web application.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "promotion_decision"
CLASSES = ["PROMOTED", "REPEAT", "REVIEW"]

# Original (source) academic inputs required for a prediction ----------------------------------
CATEGORICAL_INPUTS = ["programme"]
NUMERIC_INPUTS = ["level", "semester_1_avg", "semester_2_avg", "attendance", "registered_modules",
                  "passed_modules", "failed_modules", "registered_credits", "earned_credits",
                  "core_modules_failed", "reassessment_modules", "previous_repeats"]
RAW_INPUTS = CATEGORICAL_INPUTS + NUMERIC_INPUTS
# Only these may be estimated, and ONLY for historical training rows (never at inference time)
IMPUTABLE = ["semester_1_avg", "semester_2_avg", "attendance"]

# Excluded on purpose (documented in the report) ------------------------------------------------
EXCLUDED = {
    "student_id": "arbitrary identifier", "student_name": "personal identifier",
    "gender": "sensitive attribute (fairness)", "age": "sensitive / not academically justified",
    "fees_balance_rwf": "sensitive financial attribute (fairness)", "admission_date": "not needed; noisy",
    "annual_avg": "contradictory in source; recomputed from semesters instead",
    "decision_recorded_at": "post-decision timestamp (leakage)", "promotion_decision": "target label",
    "notes": "free text written after the fact (leakage)", "source_system": "lineage only",
    "ingestion_batch": "lineage only", "academic_year": "used for the temporal split, not as a predictor",
}

ENGINEERED = {
    "annual_avg_calc": "mean of the two semester averages (equal 60-credit semesters)",
    "semester_change": "semester 2 minus semester 1: improving vs declining trend (temporal)",
    "min_semester_avg": "weakest semester; a low semester can trigger review",
    "pass_rate": "passed_modules / registered_modules (zero-safe)",
    "credit_completion_rate": "earned_credits / registered_credits (zero-safe)",
    "failed_core_share": "core_modules_failed / failed_modules: failures in core modules weigh more",
    "reassessment_rate": "reassessment_modules / registered_modules",
    "attendance_risk": "1 when attendance < 75 % (analytic risk indicator, not a regulation)",
    "has_previous_repeat": "1 when the student repeated a year before",
}

MODEL_NUMERIC = ["level", "semester_1_avg", "semester_2_avg", "attendance", "passed_modules", "failed_modules",
                 "core_modules_failed", "reassessment_modules", "previous_repeats", *ENGINEERED.keys()]
FLAG_COLUMNS = [f"{c}_imputed" for c in IMPUTABLE]


def _safe_div(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


class FoldImputer(BaseEstimator, TransformerMixin):
    """Median imputation for IMPUTABLE columns, fitted on the training fold only.

    Adds one transparent `<column>_imputed` flag per imputable column. Category columns are
    never imputed (a missing programme is quarantined during cleaning)."""

    def __init__(self, columns=tuple(IMPUTABLE)):
        self.columns = columns

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.medians_ = {c: float(pd.to_numeric(X[c], errors="coerce").median()) for c in self.columns}
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for c in self.columns:
            v = pd.to_numeric(X[c], errors="coerce")
            X[f"{c}_imputed"] = v.isna().astype(int)
            X[c] = v.fillna(self.medians_[c])
        return X


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Deterministic, documented engineered features (see ENGINEERED)."""

    def fit(self, X, y=None):
        return self

    def __sklearn_is_fitted__(self):  # stateless
        return True

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for c in NUMERIC_INPUTS:
            X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
        s1, s2 = X.semester_1_avg, X.semester_2_avg
        X["annual_avg_calc"] = (s1 + s2) / 2
        X["semester_change"] = s2 - s1
        X["min_semester_avg"] = np.minimum(s1, s2)
        X["pass_rate"] = _safe_div(X.passed_modules, X.registered_modules)
        X["credit_completion_rate"] = _safe_div(X.earned_credits, X.registered_credits)
        X["failed_core_share"] = _safe_div(X.core_modules_failed, X.failed_modules)
        X["reassessment_rate"] = _safe_div(X.reassessment_modules, X.registered_modules)
        X["attendance_risk"] = (X.attendance < 75).astype(int)
        X["has_previous_repeat"] = (X.previous_repeats > 0).astype(int)
        return X


class AssertFinite(BaseEstimator, TransformerMixin):
    """Guard: the final model matrix must contain no NaN/Inf (raises otherwise)."""

    def fit(self, X, y=None):
        return self

    def __sklearn_is_fitted__(self):  # stateless
        return True

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        if not np.isfinite(arr).all():
            raise ValueError("Model feature matrix contains NaN/Inf values")
        return X


def build_preprocessor() -> Pipeline:
    encode = ColumnTransformer(
        [("programme", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_INPUTS),
         ("numeric", StandardScaler(), MODEL_NUMERIC),
         ("flags", "passthrough", FLAG_COLUMNS)],
        remainder="drop", verbose_feature_names_out=False)
    return Pipeline([("impute", FoldImputer()), ("engineer", FeatureEngineer()),
                     ("encode", encode), ("finite", AssertFinite())])


def build_pipeline(classifier) -> Pipeline:
    return Pipeline([("prep", build_preprocessor()), ("clf", classifier)])


def engineered_view(df: pd.DataFrame, imputer: FoldImputer | None = None) -> pd.DataFrame:
    """Human-readable engineered features (no scaling) for display/export."""
    X = df[RAW_INPUTS].copy()
    if imputer is not None:
        X = imputer.transform(X)
    return FeatureEngineer().transform(X)
