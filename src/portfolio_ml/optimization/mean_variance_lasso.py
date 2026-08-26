"""Mean-variance Sharpe-ratio optimization with an L1 (LASSO) penalty.

Solves

    minimize_w   -Sharpe(w) + lambda * ||w||_1
    subject to   sum(w) = 1
                 lb <= w_i <= ub

where ``Sharpe(w) = (w^T mu - rf) / sqrt(w^T Sigma w)``. The L1 penalty
shrinks small, noisy allocations to exactly zero, producing a *sparse*
portfolio: a small, more implementable subset of active positions instead
of a fully dense allocation across every candidate name, at a
quantifiable cost in risk-adjusted return that the lambda-path sweep
below characterizes.

The absolute value is smoothed (``sqrt(w^2 + eps)``) so SLSQP's gradient-
based solver behaves well near zero; ``eps`` is small enough that the
smoothed penalty is indistinguishable from true L1 at reporting precision.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass
class OptimizationResult:
    weights: np.ndarray
    tickers: list[str]
    expected_return: float
    volatility: float
    sharpe_ratio: float
    n_nonzero: int
    lambda_: float
    success: bool
    message: str


def _smoothed_l1(w: np.ndarray, eps: float = 1e-8) -> float:
    return float(np.sum(np.sqrt(w**2 + eps)))


def _sharpe(w: np.ndarray, mu: np.ndarray, cov: np.ndarray, rf: float) -> float:
    port_return = w @ mu - rf
    port_vol = float(np.sqrt(max(w @ cov @ w, 1e-16)))
    return port_return / port_vol


def optimize_sparse_sharpe(
    mu: np.ndarray,
    cov: np.ndarray,
    tickers: list[str],
    lambda_l1: float = 0.01,
    risk_free_rate: float = 0.0,
    long_only: bool = True,
    weight_bounds: tuple[float, float] | None = None,
    x0: np.ndarray | None = None,
    max_iter: int = 500,
) -> OptimizationResult:
    """Maximize the L1-penalized Sharpe ratio over portfolio weights.

    Args:
        mu: (n,) expected returns (e.g. model forecasts, annualized).
        cov: (n, n) covariance matrix of returns (annualized).
        tickers: asset labels aligned with ``mu``/``cov``.
        lambda_l1: L1 penalty strength; 0 recovers the classic tangency
            portfolio, larger values push more weights to exactly zero.
        risk_free_rate: rf used in the Sharpe ratio.
        long_only: if True, bounds default to [0, 1] per asset; if False
            and ``weight_bounds`` is not given, bounds default to [-1, 1].
        weight_bounds: explicit (lb, ub) applied to every asset, overrides
            ``long_only`` defaults.
        x0: optional warm-start weights (defaults to equal-weight).
    """
    n = len(mu)
    if weight_bounds is not None:
        lb, ub = weight_bounds
    else:
        lb, ub = (0.0, 1.0) if long_only else (-1.0, 1.0)
    bounds = [(lb, ub)] * n

    if x0 is None:
        x0 = np.full(n, 1.0 / n)

    def objective(w: np.ndarray) -> float:
        return -_sharpe(w, mu, cov, risk_free_rate) + lambda_l1 * _smoothed_l1(w)

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    result = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": max_iter, "ftol": 1e-10},
    )

    weights = result.x
    exp_ret = float(weights @ mu)
    vol = float(np.sqrt(max(weights @ cov @ weights, 0.0)))
    sharpe = (exp_ret - risk_free_rate) / vol if vol > 0 else 0.0

    return OptimizationResult(
        weights=weights,
        tickers=tickers,
        expected_return=exp_ret,
        volatility=vol,
        sharpe_ratio=sharpe,
        n_nonzero=int(np.sum(np.abs(weights) > 1e-4)),
        lambda_=lambda_l1,
        success=bool(result.success),
        message=str(result.message),
    )


def sparsify_weights(
    weights: np.ndarray, threshold: float = 1e-3
) -> np.ndarray:
    """Hard-threshold near-zero weights to exactly zero and renormalize to sum to 1.

    Useful for cleaning up the smoothed-L1 solution (which drives weights
    close to, but not exactly, zero) into a portfolio with a small,
    explicit set of active positions.
    """
    w = weights.copy()
    w[np.abs(w) < threshold] = 0.0
    total = w.sum()
    if total != 0:
        w = w / total
    return w


def lambda_sweep(
    mu: np.ndarray,
    cov: np.ndarray,
    tickers: list[str],
    lambdas: np.ndarray | None = None,
    risk_free_rate: float = 0.0,
    long_only: bool = True,
) -> list[OptimizationResult]:
    """Sweep the L1 penalty strength to trace the sparsity/Sharpe frontier.

    Warm-starts each solve from the previous lambda's solution for a
    smoother, faster path.
    """
    if lambdas is None:
        lambdas = np.logspace(-4, -1, 15)

    results = []
    x0 = None
    for lam in lambdas:
        res = optimize_sparse_sharpe(
            mu, cov, tickers, lambda_l1=float(lam),
            risk_free_rate=risk_free_rate, long_only=long_only, x0=x0,
        )
        results.append(res)
        x0 = res.weights
    return results
