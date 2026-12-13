"""Compute the dashboard indicators exposed by the API and the UI.

Reads the cached feature table (which keeps ``final_result`` for display and
the binary ``at_risk`` target) and writes ``artifacts/indicators.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (  # noqa: E402
    INDICATORS_FILE,
    METRICS_FILE,
    TARGET_COLUMN,
    ensure_dirs,
)
from src.features import load_features  # noqa: E402


def _rate_by(frame: pd.DataFrame, column: str, sort: bool = True) -> List[Dict]:
    """Share of at-risk students per category of ``column``."""
    grouped = (
        frame.groupby(column, dropna=False)[TARGET_COLUMN]
        .agg(at_risk_rate="mean", n_students="size")
        .reset_index()
    )
    grouped[column] = grouped[column].fillna("Unknown").astype(str)
    grouped["at_risk_rate"] = grouped["at_risk_rate"].round(4)
    if sort:
        grouped = grouped.sort_values("at_risk_rate", ascending=False)
    return grouped.to_dict(orient="records")


def _group_comparison(frame: pd.DataFrame, columns: List[str]) -> Dict[str, Dict]:
    """Mean feature values for at-risk vs success students."""
    out: Dict[str, Dict] = {}
    for col in columns:
        means = frame.groupby(TARGET_COLUMN)[col].mean().round(2)
        out[col] = {
            "success": float(means.get(0, float("nan"))),
            "at_risk": float(means.get(1, float("nan"))),
        }
    return out


def build_indicators(frame: pd.DataFrame | None = None) -> Dict:
    if frame is None:
        frame = load_features()

    indicators = {
        "overview": {
            "n_students": int(len(frame)),
            "n_modules": int(frame["code_module"].nunique()),
            "n_presentations": int(
                frame.groupby(["code_module", "code_presentation"]).ngroups
            ),
            "n_regions": int(frame["region"].nunique()),
            "at_risk_rate": round(float(frame[TARGET_COLUMN].mean()), 4),
            "n_at_risk": int(frame[TARGET_COLUMN].sum()),
            "n_success": int((frame[TARGET_COLUMN] == 0).sum()),
        },
        "final_result_distribution": [
            {"final_result": str(k), "n": int(v)}
            for k, v in frame["final_result"].value_counts().items()
        ],
        "at_risk_by_education": _rate_by(frame, "highest_education"),
        "at_risk_by_age_band": _rate_by(frame, "age_band", sort=False),
        "at_risk_by_imd_band": _rate_by(frame, "imd_band"),
        "at_risk_by_region": _rate_by(frame, "region"),
        "at_risk_by_gender": _rate_by(frame, "gender", sort=False),
        "at_risk_by_disability": _rate_by(frame, "disability", sort=False),
        "at_risk_by_module": _rate_by(frame, "code_module", sort=False),
        "group_comparison": _group_comparison(
            frame,
            [
                "vle_clicks_30d",
                "vle_active_days_30d",
                "vle_distinct_sites_30d",
                "assess_submit_rate_60d",
                "assess_mean_score_60d",
                "date_registration",
                "studied_credits",
            ],
        ),
        "engagement_distribution": {
            "vle_clicks_30d_median": float(frame["vle_clicks_30d"].median()),
            "vle_clicks_30d_mean": round(float(frame["vle_clicks_30d"].mean()), 2),
            "vle_active_days_30d_mean": round(
                float(frame["vle_active_days_30d"].mean()), 2
            ),
            "no_vle_activity_30d_share": round(
                float((frame["vle_clicks_30d"] == 0).mean()), 4
            ),
            "submit_rate_60d_mean": round(
                float(frame["assess_submit_rate_60d"].mean()), 4
            ),
        },
    }

    if METRICS_FILE.exists():
        metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
        indicators["model"] = {
            "best_model": metrics.get("best_model"),
            "best_model_metrics": metrics.get("best_model_metrics"),
            "models_compared": metrics.get("models"),
            "trained_at": metrics.get("trained_at"),
        }
    return indicators


def save_indicators() -> Dict:
    ensure_dirs()
    indicators = build_indicators()
    INDICATORS_FILE.write_text(
        json.dumps(indicators, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Saved indicators -> {INDICATORS_FILE}")
    return indicators


if __name__ == "__main__":
    saved = save_indicators()
    print(json.dumps(saved["overview"], indent=2))
