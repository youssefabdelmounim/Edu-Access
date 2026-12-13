"""Feature engineering for EduAccess.

Builds the modelling table by joining:

* demographics and enrolment context (``studentInfo`` + ``courses``),
* registration timing (``studentRegistration``, without ``date_unregistration``
  which would leak the Withdrawn outcome),
* early VLE engagement (clicks up to day 14/30/60, aggregated in chunks),
* early assessment participation (submissions/scores up to day 60).

The result contains ``final_result`` (display only) and the binary target
``at_risk``; neither is ever part of the feature columns.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import pandas as pd

if __package__ in (None, ""):  # allow ``python src/features.py``
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (  # noqa: E402
    ASSESSMENT_WINDOW,
    FEATURE_COLUMNS,
    FEATURES_CACHE,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    VLE_WINDOWS,
    ensure_dirs,
)
from src.data_loader import (  # noqa: E402
    aggregate_early_assessments,
    aggregate_vle_activity,
    load_small_tables,
)

#: Numeric columns whose missing value means "nothing observed" -> 0.
ZERO_FILL_COLUMNS = [c for c in NUMERIC_FEATURES if c.startswith("vle_")] + [
    f"assess_submitted_{ASSESSMENT_WINDOW}d",
    "assess_submitted_30d",
    "assess_due_60d",
    f"assess_submit_rate_{ASSESSMENT_WINDOW}d",
    f"assess_missing_{ASSESSMENT_WINDOW}d",
]

#: ``imd_band`` values are almost ordinal bands; the raw file contains one
#: dirty value (``10-20`` without the trailing ``%``).
IMD_FIXES = {"10-20": "10-20%"}


def clean_imd_band(series: pd.Series) -> pd.Series:
    """Normalise the ``imd_band`` categories (fix dirty values, keep NaN)."""
    return series.replace(IMD_FIXES)


def build_target(student_info: pd.DataFrame) -> pd.DataFrame:
    """Add the binary ``at_risk`` target derived from ``final_result``."""
    out = student_info.copy()
    out[TARGET_COLUMN] = out["final_result"].isin(["Fail", "Withdrawn"]).astype("int8")
    return out


def build_feature_table(
    tables: Dict[str, pd.DataFrame] | None = None,
    vle_activity: pd.DataFrame | None = None,
    early_assessments: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Assemble the full modelling table from the raw OULAD tables."""
    if tables is None:
        tables = load_small_tables()

    info = build_target(tables["student_info"])
    info["imd_band"] = clean_imd_band(info["imd_band"])

    registration = tables["student_registration"][
        ["code_module", "code_presentation", "id_student", "date_registration"]
    ]

    courses = tables["courses"].rename(
        columns={"module_presentation_length": "module_presentation_length"}
    )

    keys = ["code_module", "code_presentation", "id_student"]
    frame = info.merge(registration, on=keys, how="left")
    frame = frame.merge(
        courses[["code_module", "code_presentation", "module_presentation_length"]],
        on=["code_module", "code_presentation"],
        how="left",
    )

    if vle_activity is None:
        vle_activity = aggregate_vle_activity(windows=VLE_WINDOWS)
    if early_assessments is None:
        early_assessments = aggregate_early_assessments(window=ASSESSMENT_WINDOW)

    frame = frame.merge(vle_activity, on=keys, how="left")
    frame = frame.merge(early_assessments, on=keys, how="left")

    for col in ZERO_FILL_COLUMNS:
        if col in frame.columns:
            frame[col] = frame[col].fillna(0)

    missing = [c for c in FEATURE_COLUMNS if c not in frame.columns]
    if missing:
        raise RuntimeError(f"Feature engineering produced no column: {missing}")
    return frame


def leakage_check(frame: pd.DataFrame) -> None:
    """Raise if known leakage columns sneak into the feature set."""
    forbidden = {"final_result", TARGET_COLUMN, "date_unregistration",
                 "date_submitted", "score"}
    present = forbidden.intersection(FEATURE_COLUMNS)
    if present:
        raise AssertionError(f"Leakage: forbidden feature columns {sorted(present)}")
    if TARGET_COLUMN not in frame.columns:
        raise AssertionError(f"Target column {TARGET_COLUMN} missing from table")


def build_and_cache(force: bool = False) -> pd.DataFrame:
    """Build the feature table and cache it under ``artifacts/features.csv``."""
    if FEATURES_CACHE.exists() and not force:
        return pd.read_csv(FEATURES_CACHE, dtype={"id_student": "int64"})
    ensure_dirs()
    frame = build_feature_table()
    leakage_check(frame)
    frame.to_csv(FEATURES_CACHE, index=False)
    return frame


def load_features() -> pd.DataFrame:
    """Load the cached feature table (building it on first use)."""
    return build_and_cache(force=False)


if __name__ == "__main__":
    df = build_and_cache(force=True)
    print(f"Feature table: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Saved -> {FEATURES_CACHE}")
    print(df[TARGET_COLUMN].value_counts().to_dict())
