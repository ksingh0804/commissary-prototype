"""Baseline models: rule-based heuristic and logistic regression."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from commissary.config import ARTIFACTS, FEATURE_COLUMNS, RULE_BUFFER_DAYS


def rule_based_predict(df: pd.DataFrame, buffer_days: float = RULE_BUFFER_DAYS) -> np.ndarray:
    """Predict low stock if days_of_cover < lead_time + buffer."""
    cover = df["days_of_cover"].to_numpy(dtype=float)
    lead = df["lead_time_days"].to_numpy(dtype=float)
    return (cover < (lead + buffer_days)).astype(int)


def _metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None,
) -> dict[str, float]:
    out: dict[str, float] = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_score is not None and len(np.unique(y_true)) > 1:
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
    else:
        out["roc_auc"] = float("nan")
    return out


def train_logistic(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str] | None = None,
) -> tuple[Pipeline, dict[str, Any], np.ndarray, np.ndarray]:
    """Fit standardized logistic regression; return model, metrics, preds, scores."""
    cols = feature_cols or FEATURE_COLUMNS
    x_train = train[cols]
    y_train = train["low_stock_next_7d"].astype(int)
    x_test = test[cols]
    y_test = test["low_stock_next_7d"].astype(int)

    model: Pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    scores = model.predict_proba(x_test)[:, 1]
    preds = (scores >= 0.5).astype(int)
    metrics = _metrics(y_test.to_numpy(), preds, scores)
    metrics["n_train"] = int(len(train))
    metrics["n_test"] = int(len(test))
    metrics["positive_rate_test"] = float(y_test.mean())
    return model, metrics, preds, scores


def evaluate_rule_baseline(test: pd.DataFrame) -> tuple[dict[str, float], np.ndarray]:
    y_true = test["low_stock_next_7d"].astype(int).to_numpy()
    preds = rule_based_predict(test)
    # Use inverted days_of_cover as a crude ranking score for ROC-AUC.
    scores = (-test["days_of_cover"]).to_numpy(dtype=float)
    metrics = _metrics(y_true, preds, scores)
    metrics["n_test"] = int(len(test))
    metrics["positive_rate_test"] = float(y_true.mean())
    return metrics, preds


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    path: Path,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["ok", "low_stock"]).plot(ax=ax, colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def save_metrics(metrics: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {
        k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in metrics.items()
    }
    path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    return path


def run_baselines(
    train: pd.DataFrame,
    test: pd.DataFrame,
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """Train/evaluate both baselines and persist metrics + confusion matrices."""
    out_dir = artifacts_dir or ARTIFACTS
    out_dir.mkdir(parents=True, exist_ok=True)

    rule_metrics, rule_preds = evaluate_rule_baseline(test)
    _, log_metrics, log_preds, _ = train_logistic(train, test)

    y_true = test["low_stock_next_7d"].astype(int).to_numpy()
    save_confusion_matrix(
        y_true,
        rule_preds,
        "Rule baseline confusion matrix",
        out_dir / "confusion_matrix_rule.png",
    )
    save_confusion_matrix(
        y_true,
        log_preds,
        "Logistic regression confusion matrix",
        out_dir / "confusion_matrix_logistic.png",
    )

    payload = {
        "rule_based": rule_metrics,
        "logistic_regression": log_metrics,
        "feature_columns": FEATURE_COLUMNS,
        "rule": "days_of_cover < lead_time_days + buffer",
        "rule_buffer_days": RULE_BUFFER_DAYS,
    }
    save_metrics(payload, out_dir / "baseline_metrics.json")
    return payload
