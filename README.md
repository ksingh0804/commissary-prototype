# Commissary Low-Stock Predictor

**Kaustubh Singh** — Army supply veteran · M.S. Data Science · Defense Commissary grocery operations → AI engineering

5-day portfolio prototype: predict which commissary products will run low in the next 7 days, compare ML models, and (later) explain predictions in plain English with an AI agent.

> **Synthetic data only.** Nothing here is real Defense Commissary Agency (DeCA) sales, inventory, or pricing. The generator invents ~50 SKUs and a year of daily history so the pipeline can be demonstrated without operational access. Assumptions are documented in [`data/raw/DATA_ASSUMPTIONS.md`](data/raw/DATA_ASSUMPTIONS.md) and [`src/commissary/config.py`](src/commissary/config.py).

## 5-day roadmap

| Day | Focus |
|-----|--------|
| **1 (this PR)** | Project scaffold, synthetic data, feature/label pipeline, rule + logistic baselines, tests, CI |
| **2–3** | Linear regression / Random Forest / XGBoost comparison for classification + 7-day demand regression |
| **4** | Explain-the-prediction AI agent (plain-English reasons for a SKU forecast) |
| **5** | Polish, demo notebook, portfolio write-up |

## Quickstart

Requires **Python 3.11+**.

```bash
python -m pip install -e .

# Full Day 1 pipeline: generate → features/labels → train baselines
python -m commissary.pipeline all

# Or step by step
python -m commissary.pipeline generate
python -m commissary.pipeline features
python -m commissary.pipeline train
```

Optional XGBoost extra (reserved for Day 2):

```bash
python -m pip install -e ".[xgboost]"
```

Run checks locally:

```bash
ruff check src tests
pytest -q
```

## What Day 1 delivers

### Data (synthetic)

- **50 SKUs** across produce, dairy, meat, frozen, bakery, dry goods, household
- **365 days** of daily rows per SKU (`units_sold`, `on_hand`, deliveries, price, promo / payday / holiday flags, lead time, stockouts)
- Military payday demand spikes on the **1st and 15th**, weekday seasonality, supplier delays, reorder-point inventory
- Committed sample: `data/raw/daily_sales_sample.csv`; full regenerate via the CLI

### Features & target

- Cleaning: missing fills, non-negative clips, per-SKU outlier caps
- Features: lagged sales (1/7/14), shifted rolling means (7/14/28), day of week, payday / promo / holiday flags, `days_of_cover = on_hand / avg daily demand`, lead time, on-hand, price
- Labels: `low_stock_next_7d` (binary) and `demand_next_7d` (for Day 2–3 regression)
- **Time-based** train/test split (last ~20% of calendar); no shuffle, no future leakage in features

### Baselines

1. **Rule:** predict low stock if `days_of_cover < lead_time_days + 2`
2. **Logistic regression:** standardized features, balanced class weights

Artifacts land in `artifacts/` (`baseline_metrics.json`, confusion-matrix PNGs).

## Day 1 baseline results

Test period starts **2024-10-16** · 13,750 train rows · 3,450 test rows · positive rate ≈ 31.4%.

| Model | Precision | Recall | F1 | ROC-AUC |
|-------|-----------|--------|-----|---------|
| Rule (`days_of_cover < lead_time + 2`) | 0.670 | 0.778 | 0.720 | 0.783 |
| Logistic regression | 0.619 | 0.838 | 0.712 | **0.871** |

Logistic regression lifts ranking quality (ROC-AUC) and recall versus the simple cover rule; the rule remains a strong, interpretable floor for Day 2–3 model comparisons.

![Rule confusion matrix](artifacts/confusion_matrix_rule.png)

![Logistic confusion matrix](artifacts/confusion_matrix_logistic.png)

## Project layout

```
src/commissary/     # generate, features, labels, models, pipeline CLI
tests/              # generator, leakage, labels, baseline smoke tests
data/raw/           # synthetic CSV + assumptions note
data/processed/     # featured/labeled table + metrics copy
artifacts/          # metrics JSON + confusion matrices
notebooks/          # Day 1 EDA stub
.github/workflows/  # ruff + pytest on Python 3.11/3.12
```

## Author

Built as a career-transition portfolio piece by **Kaustubh Singh**, connecting Army supply-chain experience and commissary retail operations with applied data science / AI engineering.
