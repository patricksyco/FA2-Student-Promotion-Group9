"""Reproducible, non-interactive model export (same code path as the notebook).

    python scripts/train_export.py

Reads ONLY the training database (student_promotion_lo2_lab), writes derived quality tables there,
trains/tunes/evaluates and saves models/promotion_pipeline.joblib + models/model_metadata.json.
Production (the deployment DB / web app) never trains: it only loads the verified artifact.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.config import MODELS_DIR, OUTPUTS_DIR  # noqa: E402
from ml.db import train_conn  # noqa: E402
from ml.model_store import load_model, save_model  # noqa: E402
from ml.training import (build_metadata, drift_reference, evaluate, load_raw, run_baselines,  # noqa: E402
                         run_cleaning, select_best, temporal_group_split, tune_models, write_clean_outputs, xy)


def main():
    OUTPUTS_DIR.mkdir(exist_ok=True)
    with train_conn() as conn:
        sy_raw, mr_raw = load_raw(conn)
        clean_sy, q_sy, clean_mr, q_mr, issues = run_cleaning(sy_raw, mr_raw)
        print("derived tables:", write_clean_outputs(conn, clean_sy, q_sy, clean_mr, q_mr, issues))
    train, test = temporal_group_split(clean_sy)
    X, y, g = xy(train)
    rows = run_baselines(X, y, g)
    res, searches = tune_models(X, y, g)
    comparison = pd.DataFrame(rows + res)
    print(comparison.round(3).to_string())
    best = select_best(comparison)
    model = searches[best].best_estimator_
    Xt, yt, _ = xy(test)
    metrics = evaluate(model, Xt, yt)          # the ONE hold-out evaluation
    print(best, {k: metrics[k] for k in ("accuracy", "balanced_accuracy", "macro_f1")})
    meta = save_model(model, build_metadata(best, searches[best].best_params_, comparison, metrics,
                                            len(train), len(test)))
    (MODELS_DIR / "drift_reference.json").write_text(json.dumps(drift_reference(train), indent=2))
    reloaded, _ = load_model()
    assert (reloaded.predict(Xt) == model.predict(Xt)).all(), "reload mismatch"
    print("saved + verified", meta["artifact"], meta["sha256"][:16])


if __name__ == "__main__":
    main()
