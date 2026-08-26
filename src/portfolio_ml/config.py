"""Central configuration for a full pipeline run."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PipelineConfig:
    universe_size: int = 382
    n_days: int = 1512               # ~6 trading years of synthetic history
    forward_horizon: int = 30        # trading days ahead to forecast
    pca_variance_threshold: float = 0.95
    seq_len: int = 20                # trailing window fed to LSTM / MLR
    target_ticker: str | None = None  # defaults to universe[0] if unset
    ridge_alpha: float = 1.0
    lasso_lambda: float = 0.01
    long_only: bool = True
    risk_free_rate: float = 0.0
    random_seed: int = 42
