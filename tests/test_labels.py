"""Tests for label construction and time-based split."""

from __future__ import annotations

import numpy as np
import pandas as pd

from commissary.features import add_features
from commissary.generate import generate_daily_history
from commissary.labels import add_targets, time_based_split


def _featured(n_skus: int = 4, n_days: int = 50) -> pd.DataFrame:
    raw = generate_daily_history(n_skus=n_skus, n_days=n_days, seed=3)
    return add_features(raw)


def test_targets_binary_and_horizon_nan_at_tail() -> None:
    feat = _featured()
    labeled = add_targets(feat, horizon=7)
    # Last 7 rows per SKU should have NaN labels.
    for _, g in labeled.groupby("sku_id"):
        g = g.sort_values("date")
        assert g["low_stock_next_7d"].iloc[-7:].isna().all()
        assert g["demand_next_7d"].iloc[-7:].isna().all()
        head = g["low_stock_next_7d"].iloc[:-7]
        assert set(head.dropna().unique()).issubset({0.0, 1.0})


def test_demand_next_7d_matches_manual_sum() -> None:
    feat = _featured(n_skus=2, n_days=40)
    labeled = add_targets(feat, horizon=7)
    g = labeled[labeled["sku_id"] == labeled["sku_id"].iloc[0]].sort_values("date")
    i = 10
    expected = g["units_sold"].iloc[i + 1 : i + 8].sum()
    actual = g["demand_next_7d"].iloc[i]
    assert np.isclose(actual, expected)


def test_time_based_split_no_overlap_and_ordered() -> None:
    feat = _featured(n_skus=3, n_days=80)
    labeled = add_targets(feat)
    ready = labeled.dropna(subset=["low_stock_next_7d"])
    train, test, cutoff = time_based_split(ready, test_fraction=0.25)
    assert train["date"].max() < cutoff
    assert test["date"].min() >= cutoff
    assert len(train) > 0 and len(test) > 0
    # No shared dates across splits.
    assert set(train["date"]).isdisjoint(set(test["date"]))


def test_low_stock_label_detects_forced_stockout() -> None:
    """If on_hand is zero for the next week, label should be 1."""
    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    rows = []
    for i, d in enumerate(dates):
        rows.append(
            {
                "date": d,
                "sku_id": "SKU001",
                "sku_name": "Test",
                "category": "dairy",
                "units_sold": 5.0,
                "on_hand": 0.0 if i >= 5 else 50.0,
                "delivery_qty": 0.0,
                "reorder_placed": 0,
                "order_qty": 0.0,
                "lead_time_days": 3,
                "price": 3.0,
                "is_promo": 0,
                "is_payday": 0,
                "is_holiday": 0,
                "day_of_week": int(d.day_of_week),
                "stockout": 1 if i >= 5 else 0,
                "potential_demand": 5.0,
                "safety_stock_units": 10.0,
            }
        )
    raw = pd.DataFrame(rows)
    feat = add_features(raw)
    labeled = add_targets(feat, horizon=7)
    # Day index 0 looks ahead into days that eventually stock out.
    day0 = labeled.sort_values("date").iloc[0]
    assert day0["low_stock_next_7d"] == 1.0
