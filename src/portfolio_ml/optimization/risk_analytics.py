"""Portfolio risk and sparsification analytics.

Reporting utilities used to characterize a candidate portfolio's risk
profile and the concentration/diversification effects of L1
sparsification: volatility, Sharpe ratio, drawdown, VaR/CVaR,
concentration (Herfindahl index / effective number of holdings), and
turnover relative to a reference portfolio.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def annualize_return(daily_returns: np.ndarray) -> float:
    return float(np.mean(daily_returns) * TRADING_DAYS_PER_YEAR)


def annualize_volatility(daily_returns: np.ndarray) -> float:
    return float(np.std(daily_returns, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))


def sharpe_ratio(daily_returns: np.ndarray, risk_free_rate: float = 0.0) -> float:
    ann_ret = annualize_return(daily_returns)
    ann_vol = annualize_volatility(daily_returns)
    return (ann_ret - risk_free_rate) / ann_vol if ann_vol > 0 else 0.0


def max_drawdown(cum_returns: np.ndarray) -> float:
    """Maximum peak-to-trough drawdown of a cumulative wealth series."""
    running_max = np.maximum.accumulate(cum_returns)
    drawdowns = cum_returns / running_max - 1.0
    return float(drawdowns.min())


def historical_var(daily_returns: np.ndarray, confidence: float = 0.95) -> float:
    """Historical (empirical) Value-at-Risk at the given confidence level.

    Returned as a positive loss magnitude (e.g. 0.02 == a 2% VaR).
    """
    return float(-np.percentile(daily_returns, 100 * (1 - confidence)))


def conditional_var(daily_returns: np.ndarray, confidence: float = 0.95) -> float:
    """Historical Conditional VaR (expected shortfall) beyond the VaR threshold."""
    var = historical_var(daily_returns, confidence)
    tail_losses = daily_returns[daily_returns <= -var]
    if tail_losses.size == 0:
        return var
    return float(-tail_losses.mean())


def herfindahl_index(weights: np.ndarray) -> float:
    """Sum of squared weights; higher = more concentrated."""
    return float(np.sum(weights**2))


def effective_n_holdings(weights: np.ndarray) -> float:
    """Inverse-Herfindahl 'effective number of holdings' diversification measure."""
    hhi = herfindahl_index(weights)
    return float(1.0 / hhi) if hhi > 0 else 0.0


def turnover(weights_a: np.ndarray, weights_b: np.ndarray) -> float:
    """One-way turnover between two weight vectors (e.g. dense vs. sparsified)."""
    return float(np.sum(np.abs(weights_a - weights_b)) / 2.0)


def portfolio_return_series(
    asset_returns: pd.DataFrame, weights: np.ndarray
) -> pd.Series:
    """Combine per-asset daily return series into a portfolio return series."""
    return pd.Series(asset_returns.to_numpy() @ weights, index=asset_returns.index)


def risk_report(
    weights: np.ndarray,
    asset_returns: pd.DataFrame,
    risk_free_rate: float = 0.0,
    confidence: float = 0.95,
    reference_weights: np.ndarray | None = None,
) -> dict:
    """Build a full risk/sparsification report for a weight vector.

    ``asset_returns`` is a (dates x n_assets) daily-return panel aligned
    with ``weights``.
    """
    port_returns = portfolio_return_series(asset_returns, weights).to_numpy()
    cum_wealth = np.cumprod(1 + port_returns)

    report = {
        "annualized_return": annualize_return(port_returns),
        "annualized_volatility": annualize_volatility(port_returns),
        "sharpe_ratio": sharpe_ratio(port_returns, risk_free_rate),
        "max_drawdown": max_drawdown(cum_wealth),
        "historical_var_95": historical_var(port_returns, confidence),
        "conditional_var_95": conditional_var(port_returns, confidence),
        "herfindahl_index": herfindahl_index(weights),
        "effective_n_holdings": effective_n_holdings(weights),
        "n_nonzero_positions": int(np.sum(np.abs(weights) > 1e-6)),
        "gross_exposure": float(np.sum(np.abs(weights))),
        "net_exposure": float(np.sum(weights)),
    }

    if reference_weights is not None:
        report["turnover_vs_reference"] = turnover(weights, reference_weights)

    return report
