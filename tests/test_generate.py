"""Tests for the synthetic data generator."""

from __future__ import annotations

import pandas as pd

from commissary.generate import build_sku_catalog, generate_daily_history


def test_generator_reproducible() -> None:
    a = generate_daily_history(n_skus=12, n_days=30, seed=42)
    b = generate_daily_history(n_skus=12, n_days=30, seed=42)
    pd.testing.assert_frame_equal(a, b)


def test_generator_different_seeds_differ() -> None:
    a = generate_daily_history(n_skus=12, n_days=30, seed=1)
    b = generate_daily_history(n_skus=12, n_days=30, seed=2)
    assert not a["units_sold"].equals(b["units_sold"])


def test_sku_catalog_size_and_categories() -> None:
    skus = build_sku_catalog(n_skus=50, seed=42)
    assert len(skus) == 50
    categories = {s.category for s in skus}
    expected = {
        "produce",
        "dairy",
        "meat",
        "frozen",
        "bakery",
        "dry_goods",
        "household",
    }
    assert categories == expected


def test_generator_sane_ranges() -> None:
    df = generate_daily_history(n_skus=20, n_days=60, seed=42)
    assert len(df) == 20 * 60
    assert (df["units_sold"] >= 0).all()
    assert (df["on_hand"] >= 0).all()
    assert (df["price"] > 0).all()
    assert (df["lead_time_days"] >= 1).all()
    assert df["is_promo"].isin([0, 1]).all()
    assert df["is_payday"].isin([0, 1]).all()
    # Paydays should appear (1st / 15th within 60 days from 2024-01-01).
    assert df["is_payday"].sum() > 0
    assert df["sku_id"].nunique() == 20
    assert set(df["day_of_week"].unique()).issubset(set(range(7)))
