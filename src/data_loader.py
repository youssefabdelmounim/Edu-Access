"""Loaders for the OULAD dataset.

The raw CSV files are never modified. ``studentVle.csv`` (453 MB, 10.6 M
rows) is read in chunks and aggregated on the fly so the full file never has
to fit in memory at once.
"""

from __future__ import annotations

from typing import Dict, Iterable, List

import pandas as pd

from .config import (
    ASSESSMENT_WINDOW,
    TOP_ACTIVITY_TYPES,
    VLE_WINDOWS,
    dataset_path,
)

SMALL_TABLES = (
    "student_info",
    "student_registration",
    "student_assessment",
    "assessments",
    "courses",
    "vle",
)


def load_table(name: str) -> pd.DataFrame:
    """Load one of the OULAD tables by logical name."""
    return pd.read_csv(dataset_path(name))


def load_small_tables() -> Dict[str, pd.DataFrame]:
    """Load every table except the huge ``studentVle.csv``."""
    return {name: load_table(name) for name in SMALL_TABLES}


def aggregate_vle_activity(
    windows: Iterable[int] = VLE_WINDOWS,
    chunksize: int = 1_000_000,
    vle_lookup: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Aggregate VLE clicks per student and per early-detection window.

    Returns one row per ``(code_module, code_presentation, id_student,
    window_days)`` with engagement metrics computed only from click events
    dated ``<= window_days`` relative to the presentation start.
    """
    windows = tuple(sorted(int(w) for w in windows))
    max_window = max(windows)
    if vle_lookup is None:
        vle_lookup = load_table("vle")
    site_activity = vle_lookup.set_index("id_site")["activity_type"]

    per_window: Dict[int, List[pd.DataFrame]] = {w: [] for w in windows}

    reader = pd.read_csv(dataset_path("student_vle"), chunksize=chunksize)
    for chunk in reader:
        chunk = chunk[["code_module", "code_presentation", "id_student",
                       "id_site", "date", "sum_click"]].copy()
        chunk["activity_type"] = chunk["id_site"].map(site_activity)
        early = chunk[chunk["date"] <= max_window]
        if early.empty:
            continue
        keys = ["code_module", "code_presentation", "id_student"]
        for w in windows:
            part = early[early["date"] <= w]
            if part.empty:
                continue
            overall = part.groupby(keys, sort=False).agg(
                clicks=("sum_click", "sum"),
                interactions=("sum_click", "size"),
                active_days=("date", "nunique"),
                distinct_sites=("id_site", "nunique"),
                activity_types_touched=("activity_type", "nunique"),
                first_activity_date=("date", "min"),
            )
            by_type = (
                part[part["activity_type"].isin(TOP_ACTIVITY_TYPES)]
                .groupby(keys + ["activity_type"], sort=False)["sum_click"]
                .sum()
                .unstack("activity_type")
            )
            per_window[w].append(overall.join(by_type, how="left"))

    frames: List[pd.DataFrame] = []
    for w in windows:
        if not per_window[w]:
            frame = pd.DataFrame(
                columns=["code_module", "code_presentation", "id_student"]
                + ["clicks", "interactions", "active_days", "distinct_sites",
                   "activity_types_touched", "first_activity_date"]
                + list(TOP_ACTIVITY_TYPES)
            )
        else:
            frame = pd.concat(per_window[w]).groupby(
                level=list(range(3)), sort=False
            ).sum(min_count=1)
        frame = frame.reset_index()
        frame["window_days"] = w
        frames.append(frame)

    long = pd.concat(frames, ignore_index=True)
    return _pivot_vle_windows(long)


def _pivot_vle_windows(long: pd.DataFrame) -> pd.DataFrame:
    """Turn the long (one row per window) frame into a wide feature frame."""
    keys = ["code_module", "code_presentation", "id_student"]
    long = long.fillna({c: 0 for c in
                        ["clicks", "interactions", "active_days",
                         "distinct_sites", "activity_types_touched",
                         "first_activity_date"] + list(TOP_ACTIVITY_TYPES)})
    frames = []
    for metric in (["clicks", "interactions", "active_days", "distinct_sites",
                    "activity_types_touched", "first_activity_date"]
                   + list(TOP_ACTIVITY_TYPES)):
        wide = long.pivot_table(index=keys, columns="window_days",
                                values=metric, aggfunc="first")
        wide.columns = [f"{_vle_metric_name(metric)}_{int(w)}d" for w in wide.columns]
        frames.append(wide)
    out = pd.concat(frames, axis=1).reset_index()
    return out


def _vle_metric_name(metric: str) -> str:
    if metric in TOP_ACTIVITY_TYPES:
        return f"vle_clicks_{metric}"
    if metric == "clicks":
        return "vle_clicks"
    if metric == "interactions":
        return "vle_interactions"
    if metric == "active_days":
        return "vle_active_days"
    if metric == "distinct_sites":
        return "vle_distinct_sites"
    if metric == "activity_types_touched":
        return "vle_activity_types"
    if metric == "first_activity_date":
        return "vle_first_activity"
    return metric


def aggregate_early_assessments(window: int = ASSESSMENT_WINDOW) -> pd.DataFrame:
    """Early assessment-participation features per student.

    Only submissions dated ``<= window`` are considered, and ``score`` is only
    used for assessments submitted inside that window (legitimate information
    at detection time). Missed submissions inside the window are a behavioural
    signal, not leakage, because the due date has already passed at detection
    time.
    """
    keys = ["code_module", "code_presentation", "id_student"]
    sa = load_table("student_assessment")
    assessments = load_table("assessments")[
        ["id_assessment", "code_module", "code_presentation", "date"]
    ].rename(columns={"date": "due_date"})
    sa = sa.merge(assessments, on="id_assessment", how="inner")
    # OULAD sentinel: date_submitted == -1 means "submitted on the due date".
    # Using -1 directly would count far-future assessments as early submissions
    # (and leak their scores), so the effective date becomes the due date.
    sa["effective_date"] = sa["date_submitted"].where(
        sa["date_submitted"] != -1, sa["due_date"]
    )
    sa = sa.sort_values("effective_date")

    submitted = sa[(sa["effective_date"] <= window) & sa["score"].notna()]
    agg = submitted.groupby(keys, sort=False).agg(
        assess_submitted_window=("score", "size"),
        assess_mean_score_window=("score", "mean"),
        assess_last_score_window=("score", "last"),
    )

    submitted_30 = sa[(sa["effective_date"] <= 30) & sa["score"].notna()]
    agg_30 = submitted_30.groupby(keys, sort=False).size().rename(
        "assess_submitted_30d"
    )

    due = (
        assessments[assessments["due_date"] <= window]
        .groupby(["code_module", "code_presentation"], sort=False)
        .size()
        .rename("assess_due_window")
    )

    out = agg.join(agg_30, how="left").reset_index()
    out = out.merge(due.reset_index(), on=["code_module", "code_presentation"],
                    how="left")
    out["assess_submitted_window"] = out["assess_submitted_window"].fillna(0)
    out["assess_submitted_30d"] = out["assess_submitted_30d"].fillna(0)
    out["assess_due_window"] = out["assess_due_window"].fillna(0)
    out["assess_submit_rate_window"] = (
        out["assess_submitted_window"] / out["assess_due_window"].where(out["assess_due_window"] > 0)
    ).fillna(0.0)
    out["assess_missing_window"] = (
        out["assess_due_window"] - out["assess_submitted_window"]
    ).clip(lower=0)
    out = out.rename(
        columns={
            "assess_submitted_window": f"assess_submitted_{window}d",
            "assess_mean_score_window": f"assess_mean_score_{window}d",
            "assess_last_score_window": f"assess_last_score_{window}d",
            "assess_due_window": f"assess_due_{window}d",
            "assess_submit_rate_window": f"assess_submit_rate_{window}d",
            "assess_missing_window": f"assess_missing_{window}d",
        }
    )
    return out
