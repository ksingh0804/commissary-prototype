"""Smoke tests for baseline models."""

from __future__ import annotations

from commissary.features import add_features
from commissary.generate import generate_daily_history
from commissary.labels import add_targets, time_based_split
from commissary.models import evaluate_rule_baseline, train_logistic
from commissary.pipeline import _model_ready


def test_baselines_run_and_return_metrics() -> None:
    raw = generate_daily_history(n_skus=8, n_days=90, seed=11)
    labeled = add_targets(add_features(raw))
    ready = _model_ready(labeled)
    train, test, _ = time_based_split(ready, test_fraction=0.25)

    rule_metrics, rule_preds = evaluate_rule_baseline(test)
    assert len(rule_preds) == len(test)
    assert "f1" in rule_metrics
    assert "precision" in rule_metrics

    _, log_metrics, log_preds, scores = train_logistic(train, test)
    assert len(log_preds) == len(test)
    assert len(scores) == len(test)
    assert 0.0 <= log_metrics["precision"] <= 1.0
    assert 0.0 <= log_metrics["recall"] <= 1.0
