"""Central configuration: dataset/artifact paths and modelling settings.

All paths are resolved relative to the project root (the parent of ``src/``),
so scripts work no matter what the current working directory is.
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = Path(os.environ.get("EDUACCESS_DATASET_DIR", PROJECT_ROOT / "dataset"))
ARTIFACTS_DIR = Path(os.environ.get("EDUACCESS_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts"))
FIGURES_DIR = ARTIFACTS_DIR / "figures"

DATASET_FILES = {
    "student_info": "studentInfo.csv",
    "student_registration": "studentRegistration.csv",
    "student_assessment": "studentAssessment.csv",
    "assessments": "assessments.csv",
    "courses": "courses.csv",
    "student_vle": "studentVle.csv",
    "vle": "vle.csv",
}

FEATURES_CACHE = ARTIFACTS_DIR / "features.csv"
MODEL_BUNDLE = ARTIFACTS_DIR / "model_bundle.joblib"
METRICS_FILE = ARTIFACTS_DIR / "metrics.json"
INDICATORS_FILE = ARTIFACTS_DIR / "indicators.json"

# --------------------------------------------------------------------------- #
# Modelling / early-detection settings
# --------------------------------------------------------------------------- #
#: A student is considered "at risk" when the final result is Fail or
#: Withdrawn; Pass/Distinction are the success class.
TARGET_COLUMN = "at_risk"
AT_RISK_LABELS = ("Fail", "Withdrawn")
SUCCESS_LABELS = ("Pass", "Distinction")

#: Early-detection observation windows (days relative to presentation start).
#: Only data dated <= window is used, so nothing that happens later in the
#: presentation can leak into the features.
VLE_WINDOWS = (14, 30, 60)
ASSESSMENT_WINDOW = 60

#: Activity types kept as dedicated click features (most frequent in the VLE).
TOP_ACTIVITY_TYPES = ("resource", "subpage", "oucontent", "url", "forumng", "quiz")

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

NUMERIC_FEATURES = [
    "date_registration",
    "num_of_prev_attempts",
    "studied_credits",
    "module_presentation_length",
]
for _w in VLE_WINDOWS:
    NUMERIC_FEATURES += [
        f"vle_clicks_{_w}d",
        f"vle_interactions_{_w}d",
        f"vle_active_days_{_w}d",
        f"vle_distinct_sites_{_w}d",
        f"vle_activity_types_{_w}d",
        f"vle_first_activity_{_w}d",
    ]
NUMERIC_FEATURES += [f"vle_clicks_{_t}_{_w}d" for _w in VLE_WINDOWS for _t in TOP_ACTIVITY_TYPES]
NUMERIC_FEATURES += [
    "assess_due_60d",
    "assess_submitted_30d",
    "assess_submitted_60d",
    "assess_submit_rate_60d",
    "assess_missing_60d",
    "assess_mean_score_60d",
    "assess_last_score_60d",
]

CATEGORICAL_FEATURES = [
    "code_module",
    "code_presentation",
    "gender",
    "region",
    "highest_education",
    "imd_band",
    "age_band",
    "disability",
]

FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES

KEY_COLUMNS = ["code_module", "code_presentation", "id_student"]
DISPLAY_COLUMNS = KEY_COLUMNS + ["final_result", TARGET_COLUMN]


def ensure_dirs() -> None:
    """Create the artifacts directories if they do not exist yet."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def dataset_path(name: str) -> Path:
    """Return the path of a dataset file given its logical name or file name."""
    file_name = DATASET_FILES.get(name, name)
    path = DATASET_DIR / file_name
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {path}. Expected the OULAD files inside "
            f"{DATASET_DIR}."
        )
    return path
