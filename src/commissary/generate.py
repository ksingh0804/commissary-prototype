"""Seeded synthetic commissary daily sales / inventory generator.

All values are invented for a portfolio demo. They are NOT real DeCA data.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from commissary.config import (
    CATEGORY_PROFILES,
    DATA_RAW,
    HOLIDAY_DATES,
    HOLIDAY_DEMAND_MULTIPLIER,
    N_DAYS,
    N_SKUS,
    ORDER_UP_TO_DAYS,
    PAYDAY_DAYS,
    PAYDAY_DEMAND_MULTIPLIER,
    PROMO_DEMAND_MULTIPLIER,
    PROMO_PROBABILITY,
    RANDOM_SEED,
    REORDER_POINT_DAYS,
    SAFETY_DAYS_OF_COVER,
    START_DATE,
    STOCKOUT_NOISE_PROB,
    SUPPLIER_DELAY_EXTRA_DAYS,
    SUPPLIER_DELAY_PROBABILITY,
    WEEKDAY_MULTIPLIERS,
)

# Product name templates by category (synthetic branding only).
_SKU_NAMES: dict[str, list[str]] = {
    "produce": [
        "Bananas",
        "Apples",
        "Lettuce",
        "Tomatoes",
        "Onions",
        "Potatoes",
        "Carrots",
        "Grapes",
    ],
    "dairy": [
        "Whole Milk",
        "2% Milk",
        "Eggs Dozen",
        "Cheddar Cheese",
        "Yogurt Cups",
        "Butter Sticks",
        "Cream Cheese",
    ],
    "meat": [
        "Ground Beef",
        "Chicken Breast",
        "Pork Chops",
        "Bacon",
        "Turkey Deli",
        "Hot Dogs",
    ],
    "frozen": [
        "Frozen Pizza",
        "Ice Cream",
        "Frozen Broccoli",
        "Chicken Nuggets",
        "Frozen Waffles",
        "Fish Sticks",
    ],
    "bakery": [
        "White Bread",
        "Wheat Bread",
        "Bagels",
        "Dinner Rolls",
        "Tortillas",
        "Muffins",
    ],
    "dry_goods": [
        "Pasta",
        "Rice 5lb",
        "Cereal Box",
        "Peanut Butter",
        "Canned Beans",
        "Flour 5lb",
        "Sugar 4lb",
        "Coffee Grounds",
    ],
    "household": [
        "Paper Towels",
        "Toilet Paper",
        "Laundry Detergent",
        "Dish Soap",
        "Trash Bags",
        "Batteries AA",
        "Cleaning Wipes",
    ],
}


@dataclass(frozen=True)
class SkuSpec:
    sku_id: str
    name: str
    category: str
    base_demand: float
    lead_time_days: int
    base_price: float
    perishable: bool


def build_sku_catalog(n_skus: int = N_SKUS, seed: int = RANDOM_SEED) -> list[SkuSpec]:
    """Allocate SKUs across categories with small random demand/price noise."""
    rng = np.random.default_rng(seed)
    categories = list(CATEGORY_PROFILES.keys())
    # Spread SKUs evenly, then fill remainder.
    base_count = n_skus // len(categories)
    remainder = n_skus % len(categories)
    counts = {c: base_count + (1 if i < remainder else 0) for i, c in enumerate(categories)}

    skus: list[SkuSpec] = []
    sku_num = 1
    for category, count in counts.items():
        profile = CATEGORY_PROFILES[category]
        names = _SKU_NAMES[category]
        for i in range(count):
            name = names[i % len(names)]
            if i >= len(names):
                name = f"{name} Variant {i // len(names) + 1}"
            demand_noise = rng.uniform(0.75, 1.25)
            price_noise = rng.uniform(0.85, 1.15)
            lead_noise = int(rng.integers(-1, 2))
            lead = max(1, int(profile["lead_time"]) + lead_noise)
            skus.append(
                SkuSpec(
                    sku_id=f"SKU{sku_num:03d}",
                    name=name,
                    category=category,
                    base_demand=float(profile["base_demand"] * demand_noise),
                    lead_time_days=lead,
                    base_price=float(profile["base_price"] * price_noise),
                    perishable=bool(profile["perishable"]),
                )
            )
            sku_num += 1
    return skus


def _is_payday(ts: pd.Timestamp) -> bool:
    return int(ts.day) in PAYDAY_DAYS


def _is_holiday(ts: pd.Timestamp) -> bool:
    return ts.strftime("%Y-%m-%d") in HOLIDAY_DATES


def generate_daily_history(
    n_skus: int = N_SKUS,
    n_days: int = N_DAYS,
    start_date: str = START_DATE,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Simulate ~1 year of daily demand, inventory, and deliveries per SKU.

    Synthetic assumptions (documented, not DeCA):
    - Demand = base * weekday * payday * holiday * promo * noise, floored at 0.
    - Military payday spikes on the 1st and 15th.
    - Reorder when projected cover falls below REORDER_POINT_DAYS; order up to
      ORDER_UP_TO_DAYS of cover. Lead time is SKU-specific; occasional delays.
    - On-hand cannot go negative; unmet demand is truncated (stockout).
    - Occasional random stockout shocks for realism.
    """
    rng = np.random.default_rng(seed)
    skus = build_sku_catalog(n_skus=n_skus, seed=seed)
    dates = pd.date_range(start=start_date, periods=n_days, freq="D")

    rows: list[dict[str, object]] = []

    for sku in skus:
        # Start with roughly two weeks of cover.
        on_hand = float(sku.base_demand * ORDER_UP_TO_DAYS * rng.uniform(0.8, 1.2))
        pending: list[tuple[pd.Timestamp, float]] = []  # (arrival_date, qty)

        for ts in dates:
            # Arrive deliveries scheduled for today.
            arrived = 0.0
            still_pending: list[tuple[pd.Timestamp, float]] = []
            for arrival, qty in pending:
                if arrival <= ts:
                    arrived += qty
                else:
                    still_pending.append((arrival, qty))
            pending = still_pending
            on_hand += arrived

            is_promo = bool(rng.random() < PROMO_PROBABILITY)
            weekday_mult = WEEKDAY_MULTIPLIERS[int(ts.day_of_week)]
            payday = _is_payday(ts)
            holiday = _is_holiday(ts)

            demand_mult = weekday_mult
            if payday:
                demand_mult *= PAYDAY_DEMAND_MULTIPLIER
            if holiday:
                demand_mult *= HOLIDAY_DEMAND_MULTIPLIER
            if is_promo:
                demand_mult *= PROMO_DEMAND_MULTIPLIER

            noise = float(rng.lognormal(mean=0.0, sigma=0.25))
            potential_demand = max(0.0, sku.base_demand * demand_mult * noise)

            # Rare random shock that wipes inventory (supplier / spoilage story).
            if rng.random() < STOCKOUT_NOISE_PROB:
                on_hand = max(0.0, on_hand * rng.uniform(0.0, 0.2))

            units_sold = float(min(on_hand, potential_demand))
            stockout = units_sold < potential_demand - 1e-9
            on_hand -= units_sold

            # Perishables: small overnight shrink.
            if sku.perishable and on_hand > 0:
                shrink = on_hand * float(rng.uniform(0.0, 0.02))
                on_hand -= shrink

            avg_daily = max(sku.base_demand, 1e-6)
            days_of_cover = on_hand / avg_daily
            reorder_triggered = False
            order_qty = 0.0

            if days_of_cover < REORDER_POINT_DAYS and not pending:
                target = avg_daily * ORDER_UP_TO_DAYS
                order_qty = max(0.0, target - on_hand)
                if order_qty > 0:
                    delay = 0
                    if rng.random() < SUPPLIER_DELAY_PROBABILITY:
                        delay = int(
                            rng.integers(
                                SUPPLIER_DELAY_EXTRA_DAYS[0],
                                SUPPLIER_DELAY_EXTRA_DAYS[1] + 1,
                            )
                        )
                    arrival = ts + pd.Timedelta(days=sku.lead_time_days + delay)
                    pending.append((arrival, order_qty))
                    reorder_triggered = True

            price = sku.base_price * (0.85 if is_promo else 1.0)
            price *= float(rng.uniform(0.98, 1.02))

            rows.append(
                {
                    "date": ts.normalize(),
                    "sku_id": sku.sku_id,
                    "sku_name": sku.name,
                    "category": sku.category,
                    "units_sold": round(units_sold, 3),
                    "potential_demand": round(potential_demand, 3),
                    "on_hand": round(max(on_hand, 0.0), 3),
                    "delivery_qty": round(arrived, 3),
                    "reorder_placed": int(reorder_triggered),
                    "order_qty": round(order_qty, 3),
                    "lead_time_days": sku.lead_time_days,
                    "price": round(price, 3),
                    "is_promo": int(is_promo),
                    "is_payday": int(payday),
                    "is_holiday": int(holiday),
                    "day_of_week": int(ts.day_of_week),
                    "stockout": int(stockout),
                    "safety_stock_units": round(avg_daily * SAFETY_DAYS_OF_COVER, 3),
                }
            )

    frame = pd.DataFrame(rows)
    frame = frame.sort_values(["sku_id", "date"]).reset_index(drop=True)
    return frame


def write_raw_dataset(
    path: str | None = None,
    n_skus: int = N_SKUS,
    n_days: int = N_DAYS,
    seed: int = RANDOM_SEED,
) -> Path:
    """Generate and persist the raw synthetic CSV under data/raw/."""
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    out = Path(path) if path else DATA_RAW / "daily_sales.csv"
    df = generate_daily_history(n_skus=n_skus, n_days=n_days, seed=seed)
    df.to_csv(out, index=False)

    # Tiny committed sample for quick inspection without regenerating everything.
    sample = df.head(200)
    sample_path = DATA_RAW / "daily_sales_sample.csv"
    sample.to_csv(sample_path, index=False)

    meta = DATA_RAW / "DATA_ASSUMPTIONS.md"
    meta.write_text(
        """# Synthetic data assumptions

**This is not real DeCA / commissary data.** Every field is generated for a
portfolio prototype so ML pipelines can be built without operational access.

## Generator knobs
- ~50 SKUs across produce, dairy, meat, frozen, bakery, dry goods, household
- ~365 days of daily rows per SKU starting 2024-01-01
- Seeded RNG (`RANDOM_SEED=42`) for reproducibility
- Demand multipliers: weekday pattern, military payday (1st/15th), holidays, promos
- Inventory: reorder-point / order-up-to policy with SKU lead times
- Occasional supplier delays and random stockout shocks
- Prices jitter slightly; promos discount ~15%

See `commissary.config` for numeric constants.
""",
        encoding="utf-8",
    )
    return out
