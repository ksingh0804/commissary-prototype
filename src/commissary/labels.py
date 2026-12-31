"""Target construction and time-based train/test split (no leakage)."""

from __future__ import annotations

import pandas as pd

from commissary.config import HORIZON_DAYS, SAFETY_THRESHOLD_DAYS, TEST_FRACTION


def add_targets(df: pd.DataFrame, horizon: int = HORIZON_DAYS) -> pd.DataFrame:
    """Add binary low-stock label and 7-day forward demand.

    Definitions (evaluated with future rows that are unavailable at train time
    as features — only as labels):
    - demand_next_7d: sum of units_sold over the next `horizon` calendar days
      for the same SKU (exclusive of today).
    - low_stock_next_7d: 1 if within the next `horizon` days the on-hand
      inventory falls below `avg_daily_demand * SAFETY_THRESHOLD_DAYS` OR a
      stockout occurs. Uses future on_hand / stockout columns for labeling only.

    Rows near the end of each SKU series (fewer than `horizon` future days)
    receive NaN targets and must be dropped before modeling.
    """
    out = df.sort_values(["sku_id", "date"]).copy()
    pieces: list[pd.DataFrame] = []

    for _, group in out.groupby("sku_id", sort=False):
        g = group.sort_values("date").copy()
        # Forward demand: sum of next horizon days (shift -1 then rolling forward).
        forward = g["units_sold"].iloc[::-1].rolling(window=horizon, min_periods=horizon).sum()
        g["demand_next_7d"] = forward.iloc[::-1].shift(-1)

        avg = g.get("units_sold_roll_mean_7")
        if avg is None:
            avg = g["units_sold"].shift(1).rolling(7, min_periods=3).mean()
        threshold = (avg.fillna(g["units_sold"].mean()) * SAFETY_THRESHOLD_DAYS).clip(lower=1e-6)

        # Look ahead over the next horizon days for low stock or stockout.
        future_low = pd.Series(False, index=g.index)
        for step in range(1, horizon + 1):
            future_on_hand = g["on_hand"].shift(-step)
            future_stockout = g["stockout"].shift(-step)
            # Align threshold to the future day using the same historical avg
            # (conservative; avoids using future demand to set the threshold).
            hit = (future_on_hand < threshold) | (future_stockout.fillna(0) > 0)
            future_low = future_low | hit.fillna(False)

        # Incomplete horizon -> NaN label
        has_full_horizon = g["on_hand"].shift(-horizon).notna()
        g["low_stock_next_7d"] = future_low.astype(float)
        g.loc[~has_full_horizon, "low_stock_next_7d"] = float("nan")
        g.loc[~has_full_horizon, "demand_next_7d"] = float("nan")
        pieces.append(g)

    labeled = pd.concat(pieces, ignore_index=True)
    return labeled.sort_values(["sku_id", "date"]).reset_index(drop=True)


def time_based_split(
    df: pd.DataFrame,
    test_fraction: float = TEST_FRACTION,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Split by global calendar cutoff so every SKU shares the same test window.

    No random shuffle. Features that look forward are not used; the cutoff is
    chosen on dates only.
    """
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between 0 and 1")

    dates = pd.to_datetime(df["date"]).sort_values().unique()
    if len(dates) < 10:
        raise ValueError("Need more dates to split")

    cut_index = int(len(dates) * (1.0 - test_fraction))
    cut_index = min(max(cut_index, 1), len(dates) - 1)
    cutoff = pd.Timestamp(dates[cut_index])

    train = df[pd.to_datetime(df["date"]) < cutoff].copy()
    test = df[pd.to_datetime(df["date"]) >= cutoff].copy()
    return train, test, cutoff
