"""Tests for cleaning / features — especially no future leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd

from commissary.features import add_features, clean_raw
from commissary.generate import generate_daily_history


def _tiny_raw() -> pd.DataFrame:
    return generate_daily_history(n_skus=5, n_days=40, seed=7)


def test_clean_handles_missing_and_negatives() -> None:
    raw = _tiny_raw().head(20).copy()
    raw.loc[raw.index[0], "units_sold"] = np.nan
    raw.loc[raw.index[1], "on_hand"] = -5
    cleaned = clean_raw(raw)
    assert cleaned["units_sold"].isna().sum() == 0
    assert (cleaned["on_hand"] >= 0).all()


def test_lags_do_not_use_future_sales() -> None:
    raw = _tiny_raw()
    feat = add_features(raw)
    # For each SKU, lag_1 at row t must equal units_sold at t-1.
    for _, g in feat.groupby("sku_id"):
        g = g.sort_values("date")
        expected = g["units_sold"].shift(1)
        actual = g["units_sold_lag_1"]
        mask = actual.notna()
        np.testing.assert_allclose(
            actual[mask].to_numpy(),
            expected[mask].to_numpy(),
            rtol=1e-9,
            atol=1e-9,
        )


def test_rolling_mean_excludes_current_day() -> None:
    raw = _tiny_raw()
    feat = add_features(raw)
    for _, g in feat.groupby("sku_id"):
        g = g.sort_values("date").reset_index(drop=True)
        # Manually compute shifted 7-day mean for a mid-series index.
        if len(g) < 10:
            continue
        i = 10
        window = g.loc[i - 7 : i - 1, "units_sold"]
        expected = window.mean()
        actual = g.loc[i, "units_sold_roll_mean_7"]
        assert actual == expected or np.isclose(actual, expected)


def test_mutating_future_sales_does_not_change_past_features() -> None:
    """Classic leakage probe: changing a future day's sales must not alter
    features computed for an earlier day."""
    raw = _tiny_raw()
    sku = raw["sku_id"].iloc[0]
    sku_rows = raw[raw["sku_id"] == sku].sort_values("date").reset_index(drop=True)
    assert len(sku_rows) >= 20

    base = add_features(raw)
    base_row = base[(base["sku_id"] == sku)].sort_values("date").iloc[10]

    tampered = raw.copy()
    # Inflate a clearly future day for the same SKU.
    future_date = sku_rows.loc[18, "date"]
    mask = (tampered["sku_id"] == sku) & (pd.to_datetime(tampered["date"]) == future_date)
    tampered.loc[mask, "units_sold"] = tampered.loc[mask, "units_sold"] + 1_000

    after = add_features(tampered)
    after_row = after[(after["sku_id"] == sku)].sort_values("date").iloc[10]

    feature_cols = [
        "units_sold_lag_1",
        "units_sold_lag_7",
        "units_sold_roll_mean_7",
        "days_of_cover",
    ]
    for col in feature_cols:
        a, b = base_row[col], after_row[col]
        if pd.isna(a) and pd.isna(b):
            continue
        assert np.isclose(a, b), f"Leakage detected in {col}: {a} vs {b}"
