"""Feature engineering unit tests (synthetic frames) + real-table checks."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import FEATURE_COLUMNS, TARGET_COLUMN
from src.data_loader import aggregate_early_assessments
from src.features import (
    build_feature_table,
    build_target,
    clean_imd_band,
    leakage_check,
)


def test_clean_imd_band_fixes_dirty_value():
    series = pd.Series(["10-20", "20-30%", None, "90-100%"])
    cleaned = clean_imd_band(series)
    assert cleaned.tolist()[0] == "10-20%"
    assert pd.isna(cleaned.tolist()[2])


def test_build_target_maps_fail_withdrawn_to_one():
    frame = pd.DataFrame({"final_result": ["Fail", "Withdrawn", "Pass",
                                           "Distinction"]})
    out = build_target(frame)
    assert out[TARGET_COLUMN].tolist() == [1, 1, 0, 0]


def test_leakage_check_accepts_real_features(features_frame):
    leakage_check(features_frame)


def test_no_leakage_columns_in_feature_list():
    forbidden = {"final_result", TARGET_COLUMN, "date_unregistration",
                 "date_submitted", "score"}
    assert not forbidden.intersection(FEATURE_COLUMNS)


def test_build_feature_table_with_synthetic_inputs():
    from src.config import NUMERIC_FEATURES

    tables = {
        "student_info": pd.DataFrame({
            "code_module": ["AAA", "AAA"],
            "code_presentation": ["2013J", "2013J"],
            "id_student": [1, 2],
            "gender": ["M", "F"],
            "region": ["Scotland", "Wales"],
            "highest_education": ["HE Qualification", "A Level or Equivalent"],
            "imd_band": ["10-20", None],
            "age_band": ["0-35", "35-55"],
            "num_of_prev_attempts": [0, 1],
            "studied_credits": [60, 120],
            "disability": ["N", "Y"],
            "final_result": ["Pass", "Fail"],
        }),
        "student_registration": pd.DataFrame({
            "code_module": ["AAA", "AAA"],
            "code_presentation": ["2013J", "2013J"],
            "id_student": [1, 2],
            "date_registration": [-100, -20],
            "date_unregistration": [None, 30],
        }),
        "courses": pd.DataFrame({
            "code_module": ["AAA"],
            "code_presentation": ["2013J"],
            "module_presentation_length": [268],
        }),
    }
    vle_cols = [c for c in NUMERIC_FEATURES if c.startswith("vle_")]
    assess_cols = [c for c in NUMERIC_FEATURES if c.startswith("assess_")]
    vle_activity = pd.DataFrame({
        "code_module": ["AAA", "AAA"],
        "code_presentation": ["2013J", "2013J"],
        "id_student": [1, 2],
        **{c: [0, 0] for c in vle_cols},
    })
    vle_activity["vle_clicks_30d"] = [25, 2]
    early_assessments = pd.DataFrame({
        "code_module": ["AAA", "AAA"],
        "code_presentation": ["2013J", "2013J"],
        "id_student": [1, 2],
        **{c: [0.0, 0.0] for c in assess_cols},
    })
    early_assessments["assess_submit_rate_60d"] = [1.0, 0.5]
    early_assessments["assess_mean_score_60d"] = [80.0, 50.0]
    frame = build_feature_table(tables=tables, vle_activity=vle_activity,
                                early_assessments=early_assessments)
    assert len(frame) == 2
    assert frame[TARGET_COLUMN].tolist() == [0, 1]
    # unregistration date must never survive into the modelling table
    assert "date_unregistration" not in frame.columns
    # dirty imd value repaired, missing kept as missing
    assert frame.loc[frame["id_student"] == 1, "imd_band"].iat[0] == "10-20%"
    assert pd.isna(frame.loc[frame["id_student"] == 2, "imd_band"].iat[0])
    # students without VLE rows would get NaN -> here explicit zeros
    assert frame.loc[frame["id_student"] == 2, "vle_clicks_30d"].iat[0] == 2


def test_assessment_aggregation_on_real_data():
    agg = aggregate_early_assessments(window=60)
    assert {"assess_submitted_60d", "assess_mean_score_60d",
            "assess_due_60d"}.issubset(agg.columns)
    assert len(agg) > 0
    assert (agg["assess_submitted_60d"] >= 0).all()
    assert agg["assess_mean_score_60d"].dropna().between(0, 100).all()
    assert agg["assess_submit_rate_60d"].dropna().between(0, 10).all()


def test_real_feature_table_shape_and_target(features_frame):
    assert len(features_frame) == 32593
    assert set(features_frame[TARGET_COLUMN].unique()) == {0, 1}
    for column in FEATURE_COLUMNS:
        assert column in features_frame.columns
