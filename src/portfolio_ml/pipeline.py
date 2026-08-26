"""End-to-end orchestration of the full study pipeline.

    1. Simulate (or load) a multi-asset OHLCV panel.
    2. Engineer per-ticker technical features -> wide cross-sectional matrix.
    3. PCA-reduce the feature matrix, retaining >95% variance.
    4. Train/evaluate stacked 2-layer LSTM vs. Multiple Linear Regression
       on 30-day forward returns for a target ticker.
    5. Estimate expected returns & covariance for the full universe and
       solve the L1 (LASSO) penalized mean-variance Sharpe optimization,
       sweeping the penalty to trace the sparsity/Sharpe frontier.
    6. Report risk analytics for the dense (lambda=0) vs. sparsified
       portfolio.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from portfolio_ml.config import PipelineConfig
from portfolio_ml.data.synthetic import generate_price_panel, generate_volume_panel
from portfolio_ml.data.universe import get_universe
from portfolio_ml.dimensionality.pca_pipeline import PCAResult, fit_pca_pipeline
from portfolio_ml.features.engineering import build_feature_matrix, n_expected_features
from portfolio_ml.models.train import ComparisonResult, run_model_comparison
from portfolio_ml.optimization.mean_variance_lasso import (
    OptimizationResult,
    lambda_sweep,
    optimize_sparse_sharpe,
    sparsify_weights,
)
from portfolio_ml.optimization.risk_analytics import risk_report

TRADING_DAYS_PER_YEAR = 252


@dataclass
class PipelineResults:
    tickers: list[str]
    n_features: int
    pca: PCAResult
    model_comparison: ComparisonResult
    dense_portfolio: OptimizationResult
    sparse_portfolio: OptimizationResult
    lambda_path: list[OptimizationResult]
    dense_risk_report: dict
    sparse_risk_report: dict


def estimate_moments(
    price_panel: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Annualized expected-return vector and covariance matrix from daily returns."""
    daily_returns = price_panel.pct_change().dropna(how="all").fillna(0.0)
    mu = daily_returns.mean().to_numpy() * TRADING_DAYS_PER_YEAR
    cov = daily_returns.cov().to_numpy() * TRADING_DAYS_PER_YEAR
    return mu, cov, daily_returns


def run_pipeline(config: PipelineConfig = PipelineConfig()) -> PipelineResults:
    tickers = get_universe(config.universe_size)
    target_ticker = config.target_ticker or tickers[0]

    price_panel = generate_price_panel(tickers, n_days=config.n_days, seed=config.random_seed)
    volume_panel = generate_volume_panel(price_panel, seed=config.random_seed + 1)

    X, y = build_feature_matrix(price_panel, volume_panel, forward_horizon=config.forward_horizon)
    n_features = n_expected_features(len(tickers))
    assert X.shape[1] == n_features, f"expected {n_features} features, got {X.shape[1]}"

    pca = fit_pca_pipeline(X, variance_threshold=config.pca_variance_threshold)

    y_target = y.loc[pca.scores.index, target_ticker].to_numpy()
    model_comparison = run_model_comparison(
        pca.scores.to_numpy(), y_target, seq_len=config.seq_len, ridge_alpha=config.ridge_alpha
    )

    mu, cov, _ = estimate_moments(price_panel)

    dense_portfolio = optimize_sparse_sharpe(
        mu, cov, tickers, lambda_l1=0.0,
        risk_free_rate=config.risk_free_rate, long_only=config.long_only,
    )
    sparse_portfolio = optimize_sparse_sharpe(
        mu, cov, tickers, lambda_l1=config.lasso_lambda,
        risk_free_rate=config.risk_free_rate, long_only=config.long_only,
    )
    sparse_portfolio.weights = sparsify_weights(sparse_portfolio.weights)

    path = lambda_sweep(mu, cov, tickers, risk_free_rate=config.risk_free_rate, long_only=config.long_only)

    daily_returns = price_panel.pct_change().dropna(how="all").fillna(0.0)
    dense_report = risk_report(dense_portfolio.weights, daily_returns, config.risk_free_rate)
    sparse_report = risk_report(
        sparse_portfolio.weights, daily_returns, config.risk_free_rate,
        reference_weights=dense_portfolio.weights,
    )

    return PipelineResults(
        tickers=tickers,
        n_features=n_features,
        pca=pca,
        model_comparison=model_comparison,
        dense_portfolio=dense_portfolio,
        sparse_portfolio=sparse_portfolio,
        lambda_path=path,
        dense_risk_report=dense_report,
        sparse_risk_report=sparse_report,
    )


def summarize(results: PipelineResults) -> str:
    lines = []
    lines.append(f"Universe: {len(results.tickers)} tickers, {results.n_features} engineered features")
    lines.append(
        f"PCA: {results.pca.n_components} components retain "
        f"{results.pca.cumulative_variance:.2%} of variance"
    )
    lines.append("Model comparison (30-day forward return, held-out test):")
    for name, metrics in (
        ("  LSTM (2-layer stacked)", results.model_comparison.lstm_metrics),
        ("  Multiple Linear Regression", results.model_comparison.linear_metrics),
    ):
        lines.append(
            f"{name}: RMSE={metrics['rmse']:.4f} IC={metrics['ic']:.3f} "
            f"DirAcc={metrics['directional_accuracy']:.2%}"
        )
    lines.append(
        f"Dense portfolio (lambda=0): Sharpe={results.dense_portfolio.sharpe_ratio:.3f}, "
        f"{results.dense_portfolio.n_nonzero} active positions"
    )
    lines.append(
        f"Sparse portfolio (lambda={results.sparse_portfolio.lambda_}): "
        f"Sharpe={results.sparse_portfolio.sharpe_ratio:.3f}, "
        f"{results.sparse_portfolio.n_nonzero} active positions"
    )
    lines.append(f"Sparse portfolio turnover vs. dense: {results.sparse_risk_report.get('turnover_vs_reference', float('nan')):.3f}")
    return "\n".join(lines)
