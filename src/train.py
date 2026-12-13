"""Train, compare and register the EduAccess classifiers.

Usage (from any working directory)::

    python -m src.train            # uses the cached features table
    python -m src.train --rebuild  # re-engineers the features first

Compares three classifiers with stratified cross-validation on the training
split, evaluates them on a held-out test split, writes ``artifacts/metrics.json``
and figures, then registers the best pipeline (preprocessing + model) as
``artifacts/model_bundle.joblib``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (  # noqa: E402
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    CV_FOLDS,
    FEATURE_COLUMNS,
    FIGURES_DIR,
    METRICS_FILE,
    MODEL_BUNDLE,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
    ensure_dirs,
)
from src.features import build_and_cache  # noqa: E402

# --------------------------------------------------------------------------- #
# Pipelines
# --------------------------------------------------------------------------- #
def build_preprocessor() -> ColumnTransformer:
    """Numeric: median imputation + scaling; categorical: impute + one-hot."""
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        sparse_threshold=0.0,
    )


def build_models() -> Dict[str, Pipeline]:
    """The three candidate classifiers required by the specification."""
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocess", build_preprocessor()),
                (
                    "model",
                    LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocess", build_preprocessor()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            steps=[
                ("preprocess", build_preprocessor()),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=300,
                        learning_rate=0.08,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


# --------------------------------------------------------------------------- #
# Evaluation helpers
# --------------------------------------------------------------------------- #
def compute_metrics(y_true, y_pred, y_prob) -> Dict[str, float]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred)), 4),
        "recall": round(float(recall_score(y_true, y_pred)), 4),
        "f1": round(float(f1_score(y_true, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
    }


def plot_confusion(y_true, y_pred, name: str) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Success (0)", "At risk (1)"])
    ax.set_yticks([0, 1], ["Success (0)", "At risk (1)"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix - {name}")
    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, str(value), ha="center", va="center",
                color="white" if value > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"confusion_{name}.png", dpi=120)
    plt.close(fig)


def plot_roc(curves: Dict[str, tuple], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (fpr, tpr, auc) in curves.items():
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves - model comparison")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_feature_importance(pipe: Pipeline, X_eval, y_eval, path: Path,
                            top_n: int = 20) -> None:
    """Model-agnostic permutation importance on the held-out split."""
    result = permutation_importance(
        pipe, X_eval, y_eval, n_repeats=5, random_state=RANDOM_STATE,
        scoring="f1", n_jobs=-1,
    )
    importances = result.importances_mean
    names = np.array([str(c) for c in X_eval.columns])
    order = np.argsort(importances)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(range(len(order)), importances[order][::-1])
    ax.set_yticks(range(len(order)), names[order][::-1])
    ax.set_title("Permutation importance on the test split (F1)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_precision_recall(y_true, y_prob, path: Path) -> None:
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, color="darkorange")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision / Recall curve (class: at risk)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train(rebuild_features: bool = False) -> Dict:
    ensure_dirs()
    frame = build_and_cache(force=rebuild_features)
    feature_frame = frame[FEATURE_COLUMNS]
    target = frame[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        feature_frame,
        target,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=target,
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    results: Dict[str, Dict] = {}
    curves: Dict[str, tuple] = {}
    trained: Dict[str, Pipeline] = {}

    for name, pipe in build_models().items():
        start = time.time()
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv,
                                    scoring="f1", n_jobs=-1)
        pipe.fit(X_train, y_train)
        elapsed = time.time() - start

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        metrics = compute_metrics(y_test, y_pred, y_prob)
        metrics["cv_f1_mean"] = round(float(cv_scores.mean()), 4)
        metrics["cv_f1_std"] = round(float(cv_scores.std()), 4)
        metrics["train_time_s"] = round(elapsed, 1)
        results[name] = metrics
        curves[name] = (*roc_curve(y_test, y_prob)[:2], metrics["roc_auc"])
        trained[name] = pipe

        plot_confusion(y_test, y_pred, name)
        print(f"[{name}] {metrics}")

    # The deployment model: best F1, ties broken by ROC-AUC.
    best_name = max(results, key=lambda n: (results[n]["f1"], results[n]["roc_auc"]))
    best = trained[best_name]

    report = classification_report(
        y_test, best.predict(X_test),
        target_names=["success", "at_risk"], digits=4,
    )
    print(f"\nBest model: {best_name}\n{report}")

    plot_roc(curves, FIGURES_DIR / "roc_comparison.png")
    plot_feature_importance(best, X_test, y_test,
                            FIGURES_DIR / "feature_importance.png")
    plot_precision_recall(y_test, best.predict_proba(X_test)[:, 1],
                          FIGURES_DIR / "precision_recall.png")
    plot_roc_important_files = {
        "confusion_logistic_regression.png",
        "confusion_random_forest.png",
        "confusion_hist_gradient_boosting.png",
        "roc_comparison.png",
        "feature_importance.png",
        "precision_recall.png",
    }

    payload = {
        "project": "EduAccess - early detection of learning difficulties",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_rows": int(len(frame)),
        "feature_columns": FEATURE_COLUMNS,
        "n_features": len(FEATURE_COLUMNS),
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "target": TARGET_COLUMN,
        "class_balance": {
            "at_risk": int(target.sum()),
            "success": int((target == 0).sum()),
        },
        "models": results,
        "best_model": best_name,
        "best_model_metrics": results[best_name],
        "classification_report": report,
        "figures": sorted(plot_roc_important_files),
    }
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    joblib.dump(
        {
            "pipeline": best,
            "model_name": best_name,
            "feature_columns": FEATURE_COLUMNS,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "trained_at": payload["trained_at"],
            "metrics": results[best_name],
            "all_metrics": results,
        },
        MODEL_BUNDLE,
    )
    print(f"\nSaved model bundle -> {MODEL_BUNDLE}")
    print(f"Saved metrics      -> {METRICS_FILE}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true",
                        help="re-engineer the features from the raw CSV files")
    args = parser.parse_args()
    train(rebuild_features=args.rebuild)


if __name__ == "__main__":
    main()
