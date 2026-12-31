"""Shared configuration and synthetic-data assumptions.

IMPORTANT: All data in this project is SYNTHETIC. It is not real Defense
Commissary Agency (DeCA) sales, inventory, or pricing data. Assumptions below
are invented for a portfolio demo so models and pipelines can be exercised
without access to restricted operational systems.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
ARTIFACTS = PROJECT_ROOT / "artifacts"

# ---------------------------------------------------------------------------
# Synthetic generator defaults
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
N_SKUS = 50
N_DAYS = 365
START_DATE = "2024-01-01"

# Categories and rough base daily demand / lead times / prices (synthetic).
# Lead times are in days from order to delivery at a fictional store.
CATEGORY_PROFILES: dict[str, dict[str, float]] = {
    "produce": {"base_demand": 28.0, "lead_time": 2.0, "base_price": 2.5, "perishable": 1.0},
    "dairy": {"base_demand": 22.0, "lead_time": 3.0, "base_price": 3.8, "perishable": 1.0},
    "meat": {"base_demand": 18.0, "lead_time": 3.0, "base_price": 8.5, "perishable": 1.0},
    "frozen": {"base_demand": 14.0, "lead_time": 5.0, "base_price": 5.0, "perishable": 0.0},
    "bakery": {"base_demand": 20.0, "lead_time": 2.0, "base_price": 3.2, "perishable": 1.0},
    "dry_goods": {"base_demand": 12.0, "lead_time": 7.0, "base_price": 4.0, "perishable": 0.0},
    "household": {"base_demand": 8.0, "lead_time": 10.0, "base_price": 6.5, "perishable": 0.0},
}

# Military payday spikes: 1st and 15th of each month (synthetic assumption).
PAYDAY_DAYS = {1, 15}
PAYDAY_DEMAND_MULTIPLIER = 1.55

# Weekend / weekday multipliers (Mon=0 ... Sun=6).
WEEKDAY_MULTIPLIERS = {
    0: 0.95,  # Mon
    1: 0.90,  # Tue
    2: 0.92,  # Wed
    3: 0.98,  # Thu
    4: 1.15,  # Fri
    5: 1.25,  # Sat
    6: 1.10,  # Sun
}

# Rough US federal-style holidays used only for synthetic demand bumps.
HOLIDAY_DATES = {
    "2024-01-01",
    "2024-01-15",
    "2024-02-19",
    "2024-05-27",
    "2024-06-19",
    "2024-07-04",
    "2024-09-02",
    "2024-10-14",
    "2024-11-11",
    "2024-11-28",
    "2024-12-25",
}
HOLIDAY_DEMAND_MULTIPLIER = 1.35
PROMO_DEMAND_MULTIPLIER = 1.40
PROMO_PROBABILITY = 0.08

# Inventory / reorder policy (synthetic).
SAFETY_DAYS_OF_COVER = 3.0
REORDER_POINT_DAYS = 7.0
ORDER_UP_TO_DAYS = 21.0
SUPPLIER_DELAY_PROBABILITY = 0.05
SUPPLIER_DELAY_EXTRA_DAYS = (1, 5)
STOCKOUT_NOISE_PROB = 0.01

# ---------------------------------------------------------------------------
# Feature / label / model settings
# ---------------------------------------------------------------------------
LAG_DAYS = (1, 7, 14)
ROLLING_WINDOWS = (7, 14, 28)
SAFETY_THRESHOLD_DAYS = 2.0  # low stock if on_hand < avg_demand * this
HORIZON_DAYS = 7
RULE_BUFFER_DAYS = 2.0  # rule baseline: days_of_cover < lead_time + buffer

# Time-based split: last ~20% of calendar as test (no shuffle).
TEST_FRACTION = 0.20
FEATURE_COLUMNS = [
    "units_sold_lag_1",
    "units_sold_lag_7",
    "units_sold_lag_14",
    "units_sold_roll_mean_7",
    "units_sold_roll_mean_14",
    "units_sold_roll_mean_28",
    "day_of_week",
    "is_payday",
    "is_promo",
    "is_holiday",
    "days_of_cover",
    "lead_time_days",
    "on_hand",
    "price",
]
