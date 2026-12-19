"""Reproducible end-to-end training pipeline (used by the notebook AND scripts/train_export.py).

Steps: load raw -> clean/quarantine -> write derived tables -> temporal+grouped split ->
baselines + 5 tuned classifiers with grouped stratified CV -> select on CV macro-F1 ->
ONE hold-out evaluation -> save pipeline + metadata.
"""
from __future__ import annotations

import datetime as dt
import warnings

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix,
                             f1_score)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_validate
from sklearn.svm import SVC

from .cleaning import IssueLog, clean_module_results, clean_student_year, normalise_student_id
from .db import read_sql, write_table
from .features import CLASSES, RAW_INPUTS, TARGET, build_pipeline

SEED = 42
MODEL_VERSION = "1.0.0"
warnings.filterwarnings("ignore", category=UserWarning)


# ------------------------------------------------------------------------------------ data
def load_raw(conn):
    return (read_sql("SELECT * FROM student_year_raw ORDER BY raw_id", conn),
            read_sql("SELECT * FROM module_result_raw ORDER BY raw_id", conn))


def run_cleaning(sy_raw, mr_raw):
    log = IssueLog()
    clean_sy, q_sy = clean_student_year(sy_raw, log)
    roster = set(sy_raw.student_id.map(lambda v: normalise_student_id(v)[0]).dropna())
    clean_mr, q_mr = clean_module_results(mr_raw, roster, log)
    return clean_sy, q_sy, clean_mr, q_mr, log.frame()


DDL = {
    "student_year_clean": """CREATE TABLE student_year_clean (
        raw_id INT PRIMARY KEY, student_id VARCHAR(12) NOT NULL, academic_year CHAR(9) NOT NULL,
        academic_year_start SMALLINT NOT NULL, programme VARCHAR(60) NOT NULL, level TINYINT NOT NULL,
        gender CHAR(1), age DECIMAL(5,1), admission_date DATE, fees_balance_rwf DECIMAL(12,2),
        semester_1_avg DECIMAL(5,2), semester_2_avg DECIMAL(5,2), registered_modules SMALLINT NOT NULL,
        passed_modules SMALLINT NOT NULL, failed_modules SMALLINT NOT NULL, registered_credits SMALLINT NOT NULL,
        earned_credits SMALLINT NOT NULL, attendance DECIMAL(5,2), core_modules_failed SMALLINT NOT NULL,
        reassessment_modules SMALLINT NOT NULL, previous_repeats SMALLINT NOT NULL,
        annual_avg_reported DECIMAL(10,2), annual_avg_recomputed DECIMAL(5,2), annual_avg_contradiction TINYINT,
        promotion_decision VARCHAR(10) NOT NULL, decision_recorded_at DATE, source_system VARCHAR(20),
        ingestion_batch VARCHAR(10), missing_predictors VARCHAR(100), quality_status VARCHAR(30),
        UNIQUE KEY uq_student_year (student_id, academic_year)) ENGINE=InnoDB""",
    "student_year_quarantine": """CREATE TABLE student_year_quarantine (
        raw_id INT PRIMARY KEY, student_id VARCHAR(12), academic_year VARCHAR(9), programme VARCHAR(60),
        promotion_decision VARCHAR(10), quarantine_reasons VARCHAR(255) NOT NULL) ENGINE=InnoDB""",
    "module_result_clean": """CREATE TABLE module_result_clean (
        raw_id INT PRIMARY KEY, student_id VARCHAR(12) NOT NULL, academic_year CHAR(9) NOT NULL,
        module_code VARCHAR(10) NOT NULL, module_name VARCHAR(60) NOT NULL, attempt_number TINYINT NOT NULL,
        cat_score DECIMAL(4,1) NOT NULL, exam_score DECIMAL(4,1) NOT NULL, final_score DECIMAL(5,1) NOT NULL,
        credits SMALLINT NOT NULL, module_result VARCHAR(4) NOT NULL, assessment_date DATE,
        lecturer_code VARCHAR(10), source_system VARCHAR(20),
        UNIQUE KEY uq_attempt (student_id, academic_year, module_code, attempt_number),
        CHECK (cat_score BETWEEN 0 AND 40), CHECK (exam_score BETWEEN 0 AND 60)) ENGINE=InnoDB""",
    "module_result_quarantine": """CREATE TABLE module_result_quarantine (
        raw_id INT PRIMARY KEY, student_id VARCHAR(12), module_code VARCHAR(10),
        quarantine_reasons VARCHAR(255) NOT NULL) ENGINE=InnoDB""",
    "data_issue_register": """CREATE TABLE data_issue_register (
        issue_no INT PRIMARY KEY, source_table VARCHAR(30), raw_id INT, student_id VARCHAR(12),
        column_name VARCHAR(40), raw_value VARCHAR(100), issue VARCHAR(160), action_taken VARCHAR(160),
        severity VARCHAR(12)) ENGINE=InnoDB""",
}


def write_clean_outputs(conn, clean_sy, q_sy, clean_mr, q_mr, issues) -> dict:
    """Write DERIVED quality tables into the training DB (raw tables untouched)."""
    sy = clean_sy.copy()
    for c in ("admission_date", "decision_recorded_at"):
        sy[c] = pd.to_datetime(sy[c]).dt.date
    mr = clean_mr.copy()
    mr["assessment_date"] = pd.to_datetime(mr["assessment_date"]).dt.date
    reg = issues.rename(columns={"table": "source_table", "column": "column_name", "action": "action_taken"})
    reg.insert(0, "issue_no", range(1, len(reg) + 1))
    reg["raw_value"] = reg.raw_value.str.slice(0, 100)
    counts = {
        "student_year_clean": write_table(conn, "student_year_clean", sy, DDL["student_year_clean"]),
        "student_year_quarantine": write_table(conn, "student_year_quarantine", q_sy[
            ["raw_id", "student_id", "academic_year", "programme", "promotion_decision", "quarantine_reasons"]],
            DDL["student_year_quarantine"]),
        "module_result_clean": write_table(conn, "module_result_clean", mr, DDL["module_result_clean"]),
        "module_result_quarantine": write_table(conn, "module_result_quarantine",
                                                q_mr[["raw_id", "student_id", "module_code", "quarantine_reasons"]],
                                                DDL["module_result_quarantine"]),
        "data_issue_register": write_table(conn, "data_issue_register", reg, DDL["data_issue_register"]),
    }
    return counts


# ------------------------------------------------------------------------------------ split
def temporal_group_split(df: pd.DataFrame, test_fraction_folds: int = 4):
    """Earlier academic years always train; the hold-out test set is drawn ONLY from the latest
    year, grouped by student (all rows of a student on one side) and stratified by label."""
    latest = df.academic_year_start.max()
    later = df[df.academic_year_start == latest]
    sgkf = StratifiedGroupKFold(n_splits=test_fraction_folds, shuffle=True, random_state=SEED)
    _, test_idx = next(sgkf.split(later, later[TARGET], groups=later.student_id))
    test_ids = set(later.iloc[test_idx].student_id)
    is_test = df.student_id.isin(test_ids)
    train, test = df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)
    assert not set(train.student_id) & set(test.student_id), "student leakage across split"
    return train, test


# ------------------------------------------------------------------------------------ models
def model_grid():
    """Five distinct classifiers with regularisation/depth/leaf controls against overfitting."""
    return {
        "LogisticRegression": (LogisticRegression(max_iter=5000, class_weight="balanced", random_state=SEED),
                               {"clf__C": [0.01, 0.1, 1, 10]}),
        "RandomForest": (RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED,
                                                n_jobs=-1),
                         {"clf__max_depth": [3, 5, 8, None], "clf__min_samples_leaf": [1, 3, 5]}),
        "ExtraTrees": (ExtraTreesClassifier(n_estimators=300, class_weight="balanced", random_state=SEED,
                                            n_jobs=-1),
                       {"clf__max_depth": [3, 5, 8, None], "clf__min_samples_leaf": [1, 3, 5]}),
        "HistGradientBoosting": (HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED),
                                 {"clf__learning_rate": [0.03, 0.1], "clf__max_depth": [2, 3],
                                  "clf__min_samples_leaf": [5, 15], "clf__l2_regularization": [0.0, 1.0]}),
        # SVC scores come from internal Platt-style calibration (sklearn >= 1.9 recommended form)
        "SVM_RBF": (CalibratedClassifierCV(SVC(kernel="rbf", class_weight="balanced", random_state=SEED),
                                           ensemble=False, cv=3),
                    {"clf__estimator__C": [0.1, 1, 10, 30], "clf__estimator__gamma": ["scale", 0.01, 0.1]}),
    }


def cv_splitter():
    return StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)


def run_baselines(X, y, groups):
    rows = []
    for name, clf in {"Baseline_MostFrequent": DummyClassifier(strategy="most_frequent"),
                      "Baseline_Stratified": DummyClassifier(strategy="stratified", random_state=SEED)}.items():
        cv = cross_validate(build_pipeline(clf), X, y, groups=groups, cv=cv_splitter(),
                            scoring=["f1_macro", "balanced_accuracy", "accuracy"], return_train_score=True)
        rows.append(dict(model=name, best_params="-", cv_macro_f1=cv["test_f1_macro"].mean(),
                         cv_macro_f1_std=cv["test_f1_macro"].std(), train_macro_f1=cv["train_f1_macro"].mean(),
                         cv_balanced_acc=cv["test_balanced_accuracy"].mean(), cv_accuracy=cv["test_accuracy"].mean()))
    return rows


def tune_models(X, y, groups):
    results, searches = [], {}
    for name, (clf, grid) in model_grid().items():
        gs = GridSearchCV(build_pipeline(clf), grid, scoring={"f1_macro": "f1_macro",
                                                              "balanced_accuracy": "balanced_accuracy",
                                                              "accuracy": "accuracy"},
                          refit="f1_macro", cv=cv_splitter(), n_jobs=-1, return_train_score=True)
        gs.fit(X, y, groups=groups)
        i = gs.best_index_
        cvr = gs.cv_results_
        results.append(dict(model=name, best_params=str({k.replace('clf__estimator__', '').replace('clf__', ''): v
                                                         for k, v in gs.best_params_.items()}),
                            cv_macro_f1=cvr["mean_test_f1_macro"][i], cv_macro_f1_std=cvr["std_test_f1_macro"][i],
                            train_macro_f1=cvr["mean_train_f1_macro"][i],
                            cv_balanced_acc=cvr["mean_test_balanced_accuracy"][i],
                            cv_accuracy=cvr["mean_test_accuracy"][i]))
        searches[name] = gs
    return results, searches


def select_best(comparison: pd.DataFrame) -> str:
    """Highest CV macro-F1; ties (within 0.005) broken by the smaller train-CV gap (less overfit)."""
    c = comparison[~comparison.model.str.startswith("Baseline")].copy()
    c["gap"] = c.train_macro_f1 - c.cv_macro_f1
    top = c.cv_macro_f1.max()
    return c[c.cv_macro_f1 >= top - 0.005].sort_values("gap").model.iloc[0]


def evaluate(pipeline, X_test, y_test) -> dict:
    pred = pipeline.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, pred),
        "macro_f1": f1_score(y_test, pred, average="macro"),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=CLASSES).tolist(),
        "report": classification_report(y_test, pred, labels=CLASSES, output_dict=True, zero_division=0),
        "support": {k: int((y_test == k).sum()) for k in CLASSES},
    }


def build_metadata(best_name, best_params, comparison, test_metrics, n_train, n_test) -> dict:
    return {
        "model_name": "student_promotion_advisory",
        "model_version": MODEL_VERSION,
        "algorithm": best_name,
        "hyperparameters": best_params,
        "trained_on": "student_promotion_lo2_lab.student_year_clean (supplied synthetic dataset, cleaned)",
        "evaluation_date": dt.datetime.now().isoformat(timespec="seconds"),
        "split": "temporal + grouped: 2024/2025 always train; 25% of 2025/2026 students held out (stratified)",
        "n_train": n_train, "n_test": n_test,
        "cv": "StratifiedGroupKFold(5) on training set, scoring macro-F1",
        "cv_comparison": comparison.round(4).to_dict("records"),
        "test_metrics": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in test_metrics.items()
                         if k != "report"},
        "per_class": {k: {m: round(test_metrics["report"][k][m], 4) for m in ("precision", "recall", "f1-score")}
                      for k in CLASSES},
        "advisory_notice": "Scores are model outputs, not calibrated probabilities nor academic decisions. "
                           "Registrar confirmation and Administrator approval are mandatory.",
    }


def xy(df):
    return df[RAW_INPUTS].copy(), df[TARGET].copy(), df.student_id.copy()


def set_seed():
    np.random.seed(SEED)


def drift_reference(train_df: pd.DataFrame) -> dict:
    """Reference statistics of the training inputs, used by the web app's drift monitor."""
    from .features import FeatureEngineer, NUMERIC_INPUTS
    eng = FeatureEngineer().transform(train_df[RAW_INPUTS].dropna())
    cols = NUMERIC_INPUTS + ["pass_rate", "credit_completion_rate", "semester_change"]
    return {
        "n": int(len(eng)),
        "features": {c: {"mean": float(eng[c].mean()), "std": float(eng[c].std(ddof=0) or 1.0),
                         "p05": float(eng[c].quantile(.05)), "p95": float(eng[c].quantile(.95))} for c in cols},
        "label_distribution": train_df[TARGET].value_counts(normalize=True).round(4).to_dict(),
        "programmes": sorted(train_df.programme.unique().tolist()),
    }
