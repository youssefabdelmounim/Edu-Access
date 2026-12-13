"""Model bundle and metrics tests (real artifacts)."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import FEATURE_COLUMNS, METRICS_FILE, MODEL_BUNDLE, TARGET_COLUMN


@pytest.fixture(scope="module")
def bundle():
    if not MODEL_BUNDLE.exists():
        pytest.skip("model bundle missing - run `python -m src.train` first")
    return joblib.load(MODEL_BUNDLE)


def test_bundle_contains_pipeline_and_metadata(bundle):
    assert bundle["model_name"] in {
        "logistic_regression", "random_forest", "hist_gradient_boosting"
    }
    assert bundle["feature_columns"] == FEATURE_COLUMNS
    assert hasattr(bundle["pipeline"], "predict_proba")
    assert "f1" in bundle["metrics"]


def test_prediction_single_row(bundle, features_frame):
    row = features_frame.iloc[[0]][FEATURE_COLUMNS]
    proba = bundle["pipeline"].predict_proba(row)[0]
    assert len(proba) == 2
    assert np.isclose(proba.sum(), 1.0)
    assert 0.0 <= proba[1] <= 1.0
    assert int(proba[1] >= 0.5) in (0, 1)


def test_prediction_handles_missing_values(bundle, features_frame):
    row = features_frame.iloc[[0]][FEATURE_COLUMNS].copy().astype(object)
    row.loc[:, [c for c in row.columns if c != "code_module"]] = np.nan
    proba = bundle["pipeline"].predict_proba(row)[0]
    assert np.isfinite(proba).all()


def test_metrics_file_consistent(bundle):
    assert METRICS_FILE.exists()
    payload = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    assert payload["best_model"] == bundle["model_name"]
    best = payload["models"][payload["best_model"]]
    assert best == bundle["metrics"]
    assert 0 <= best["accuracy"] <= 1 and 0 <= best["roc_auc"] <= 1
    assert set(payload["models"]) == {
        "logistic_regression", "random_forest", "hist_gradient_boosting"
    }


def test_model_beats_random_baseline(features_frame, bundle):
    """ROC-AUC of the deployed model must clearly beat a random guess."""
    y = features_frame[TARGET_COLUMN]
    X = features_frame[FEATURE_COLUMNS]
    from sklearn.metrics import roc_auc_score

    auc = roc_auc_score(y, bundle["pipeline"].predict_proba(X)[:, 1])
    assert auc > 0.75


def test_engagement_direction_is_plausible(features_frame, bundle):
    """Lower early engagement should raise the predicted risk, on average."""
    rows = features_frame[FEATURE_COLUMNS].sample(100, random_state=0).copy()
    engaged = rows.copy()
    engaged["vle_clicks_30d"] = 200
    engaged["vle_active_days_30d"] = 20
    engaged["assess_submit_rate_60d"] = 1.0
    engaged["assess_mean_score_60d"] = 95.0
    disengaged = rows.copy()
    disengaged["vle_clicks_30d"] = 0
    disengaged["vle_active_days_30d"] = 0
    disengaged["assess_submit_rate_60d"] = 0.0
    disengaged["assess_mean_score_60d"] = 30.0
    p_engaged = bundle["pipeline"].predict_proba(engaged)[:, 1]
    p_disengaged = bundle["pipeline"].predict_proba(disengaged)[:, 1]
    assert (p_disengaged > p_engaged).mean() >= 0.9
