#!/usr/bin/env python3
"""CLI entry point for the full pipeline.

Usage:
    python scripts/run_pipeline.py --universe-size 382 --n-days 1512
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from portfolio_ml.config import PipelineConfig  # noqa: E402
from portfolio_ml.pipeline import run_pipeline, summarize  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--universe-size", type=int, default=382)
    parser.add_argument("--n-days", type=int, default=1512)
    parser.add_argument("--forward-horizon", type=int, default=30)
    parser.add_argument("--pca-variance-threshold", type=float, default=0.95)
    parser.add_argument("--seq-len", type=int, default=20)
    parser.add_argument("--target-ticker", type=str, default=None)
    parser.add_argument("--lasso-lambda", type=float, default=0.01)
    parser.add_argument("--long-short", action="store_true", help="Allow short positions.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = PipelineConfig(
        universe_size=args.universe_size,
        n_days=args.n_days,
        forward_horizon=args.forward_horizon,
        pca_variance_threshold=args.pca_variance_threshold,
        seq_len=args.seq_len,
        target_ticker=args.target_ticker,
        lasso_lambda=args.lasso_lambda,
        long_only=not args.long_short,
        random_seed=args.seed,
    )
    results = run_pipeline(config)
    print(summarize(results))


if __name__ == "__main__":
    main()
