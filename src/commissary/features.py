"""Cleaning and feature engineering with strict no-future-leakage rules."""

from __future__ import annotations

import numpy as np
import pandas as pd

from commissary.config import (
    FEATURE_COLUMNS,
    LAG_DAYS,
    ROLLING_WINDOWS,
    SAFETY_THRESHOLD_DAYS,
)


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values and clip extreme outliers.

    Cleaning rules (synthetic-safe):
    - Drop rows missing sku_id or date
    - Coerce numerics; fill missing units_sold / on_hand with 0
    - Clip units_sold and on_hand to non-negative
    - Cap units_sold at the 99.5th percentile per SKU to tame outliers
    """
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.dropna(subset=["sku_id", "date"])

    numeric_cols = [
        "units_sold",
        "on_hand",
        "delivery_qty",
        "order_qty",
        "lead_time_days",
        "price",
        "potential_demand",
        "safety_stock_units",
    ]
    for col in numeric_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    out["units_sold"] = out["units_sold"].fillna(0.0).clip(lower=0.0)
    out["on_hand"] = out["on_hand"].fillna(0.0).clip(lower=0.0)

    for flag in ("is_promo", "is_payday", "is_holiday", "stockout", "reorder_placed"):
        if flag in out.columns:
            out[flag] = out[flag].fillna(0).astype(int)

    # Per-SKU outlier cap on units_sold. Percentile is for cleaning only;
    # lag/rolling features still look strictly backward.
    caps = out.groupby("sku_id")["units_sold"].transform(lambda s: float(s.quantile(0.995)))
    caps = caps.where(caps > 0, 0.0)
    out["units_sold"] = out["units_sold"].clip(upper=caps)
    out = out.sort_values(["sku_id", "date"]).reset_index(drop=True)
    return out


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build lagged / rolling features using only past information per SKU.

    Leakage controls:
    - Lags shift by k >= 1 (never include today's demand as a lag feature for
      predicting today's label that looks ahead — see labels module).
    - Rolling means use a shifted series so the current day is excluded.
    - days_of_cover uses trailing average demand, not future demand.
    """
    out = clean_raw(df)
    pieces: list[pd.DataFrame] = []

    for _, group in out.groupby("sku_id", sort=False):
        g = group.sort_values("date").copy()
        sold = g["units_sold"]

        for lag in LAG_DAYS:
            g[f"units_sold_lag_{lag}"] = sold.shift(lag)

        # Shift by 1 before rolling so the window ends at yesterday.
        sold_past = sold.shift(1)
        for window in ROLLING_WINDOWS:
            g[f"units_sold_roll_mean_{window}"] = sold_past.rolling(
                window=window, min_periods=max(1, window // 2)
            ).mean()

        avg_demand = g["units_sold_roll_mean_7"].replace(0, np.nan)
        # Fallback to lag-1 / tiny epsilon so cover is defined early in series.
        avg_demand = avg_demand.fillna(g["units_sold_lag_1"]).fillna(1e-6)
        g["days_of_cover"] = g["on_hand"] / avg_demand.replace(0, 1e-6)
        g["safety_threshold_units"] = avg_demand * SAFETY_THRESHOLD_DAYS

        pieces.append(g)

    featured = pd.concat(pieces, ignore_index=True)
    featured = featured.sort_values(["sku_id", "date"]).reset_index(drop=True)
    return featured


def feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return the modeling feature columns (NaNs dropped by caller after labels)."""
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"Missing feature columns: {missing}")
    return df[FEATURE_COLUMNS].copy()
