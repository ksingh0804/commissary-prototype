"""End-to-end Day 1 pipeline CLI.

Examples:
  python -m commissary.pipeline generate
  python -m commissary.pipeline features
  python -m commissary.pipeline train
  python -m commissary.pipeline all
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from commissary.config import ARTIFACTS, DATA_PROCESSED, DATA_RAW, FEATURE_COLUMNS
from commissary.features import add_features
from commissary.generate import write_raw_dataset
from commissary.labels import add_targets, time_based_split
from commissary.models import run_baselines


def _raw_path() -> Path:
    return DATA_RAW / "daily_sales.csv"


def _featured_path() -> Path:
    return DATA_PROCESSED / "features_labeled.csv"


def cmd_generate(args: argparse.Namespace) -> None:
    path = write_raw_dataset(
        path=args.output,
        n_skus=args.n_skus,
        n_days=args.n_days,
        seed=args.seed,
    )
    print(f"Wrote synthetic raw data -> {path}")


def cmd_features(args: argparse.Namespace) -> None:
    raw = Path(args.input) if args.input else _raw_path()
    if not raw.exists():
        raise FileNotFoundError(f"Raw data not found: {raw}. Run `generate` first.")

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(raw)
    featured = add_features(df)
    labeled = add_targets(featured)
    out = Path(args.output) if args.output else _featured_path()
    labeled.to_csv(out, index=False)
    print(f"Wrote features + labels -> {out} ({len(labeled):,} rows)")


def _model_ready(df: pd.DataFrame) -> pd.DataFrame:
    needed = FEATURE_COLUMNS + ["low_stock_next_7d", "date", "sku_id"]
    ready = df.dropna(subset=needed).copy()
    ready["low_stock_next_7d"] = ready["low_stock_next_7d"].astype(int)
    return ready


def cmd_train(args: argparse.Namespace) -> None:
    featured = Path(args.input) if args.input else _featured_path()
    if not featured.exists():
        raise FileNotFoundError(f"Feature file not found: {featured}. Run `features` first.")

    df = pd.read_csv(featured, parse_dates=["date"])
    ready = _model_ready(df)
    train, test, cutoff = time_based_split(ready)
    print(f"Train rows={len(train):,}  Test rows={len(test):,}  Cutoff={cutoff.date()}")

    artifacts = Path(args.artifacts) if args.artifacts else ARTIFACTS
    results = run_baselines(train, test, artifacts_dir=artifacts)

    # Also stash a copy under data/processed for the README table.
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    (DATA_PROCESSED / "baseline_metrics.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(results, indent=2))
    print(f"Artifacts -> {artifacts}")


def cmd_all(args: argparse.Namespace) -> None:
    cmd_generate(args)
    # Reuse defaults for subsequent steps.
    args.input = None
    args.output = None
    cmd_features(args)
    args.artifacts = getattr(args, "artifacts", None)
    cmd_train(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="commissary",
        description="Commissary low-stock prediction Day 1 pipeline",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="Write synthetic raw daily sales CSV")
    p_gen.add_argument("--output", default=None)
    p_gen.add_argument("--n-skus", type=int, default=50)
    p_gen.add_argument("--n-days", type=int, default=365)
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.set_defaults(func=cmd_generate)

    p_feat = sub.add_parser("features", help="Clean data, build features and labels")
    p_feat.add_argument("--input", default=None)
    p_feat.add_argument("--output", default=None)
    p_feat.set_defaults(func=cmd_features)

    p_train = sub.add_parser("train", help="Train rule + logistic baselines")
    p_train.add_argument("--input", default=None)
    p_train.add_argument("--artifacts", default=None)
    p_train.set_defaults(func=cmd_train)

    p_all = sub.add_parser("all", help="generate -> features -> train")
    p_all.add_argument("--output", default=None, help="Raw CSV path for generate")
    p_all.add_argument("--n-skus", type=int, default=50)
    p_all.add_argument("--n-days", type=int, default=365)
    p_all.add_argument("--seed", type=int, default=42)
    p_all.add_argument("--artifacts", default=None)
    p_all.set_defaults(func=cmd_all)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
