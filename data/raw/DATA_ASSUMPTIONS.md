# Synthetic data assumptions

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
