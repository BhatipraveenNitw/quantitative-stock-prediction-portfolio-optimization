from __future__ import annotations

import numpy as np
import pytest

from portfolio_ml.optimization.mean_variance_lasso import (
    lambda_sweep,
    optimize_sparse_sharpe,
    sparsify_weights,
)
from portfolio_ml.optimization.risk_analytics import (
    conditional_var,
    effective_n_holdings,
    herfindahl_index,
    historical_var,
    max_drawdown,
    risk_report,
    sharpe_ratio,
    turnover,
)


@pytest.fixture
def toy_moments():
    tickers = ["A", "B", "C", "D"]
    mu = np.array([0.08, 0.12, 0.05, 0.15])
    cov = np.array(
        [
            [0.04, 0.01, 0.00, 0.02],
            [0.01, 0.09, 0.01, 0.03],
            [0.00, 0.01, 0.02, 0.00],
            [0.02, 0.03, 0.00, 0.16],
        ]
    )
    return mu, cov, tickers


def test_weights_sum_to_one_and_respect_bounds(toy_moments):
    mu, cov, tickers = toy_moments
    result = optimize_sparse_sharpe(mu, cov, tickers, lambda_l1=0.0, long_only=True)
    assert result.weights.sum() == pytest.approx(1.0, abs=1e-4)
    assert (result.weights >= -1e-6).all()
    assert (result.weights <= 1 + 1e-6).all()


def test_higher_lambda_increases_sparsity(toy_moments):
    mu, cov, tickers = toy_moments
    dense = optimize_sparse_sharpe(mu, cov, tickers, lambda_l1=0.0)
    sparse = optimize_sparse_sharpe(mu, cov, tickers, lambda_l1=0.5)
    assert sparse.n_nonzero <= dense.n_nonzero


def test_sparsify_weights_thresholds_and_renormalizes():
    w = np.array([0.5, 0.0005, 0.4995, -0.0002])
    sparsified = sparsify_weights(w, threshold=1e-3)
    assert sparsified[1] == 0.0
    assert sparsified[3] == 0.0
    assert sparsified.sum() == pytest.approx(1.0, abs=1e-9)


def test_lambda_sweep_produces_nonincreasing_average_sharpe_trend(toy_moments):
    mu, cov, tickers = toy_moments
    lambdas = np.array([1e-4, 1e-1])
    results = lambda_sweep(mu, cov, tickers, lambdas=lambdas)
    assert len(results) == 2
    # A much larger L1 penalty should not improve the raw Sharpe ratio.
    assert results[1].sharpe_ratio <= results[0].sharpe_ratio + 1e-6


def test_sharpe_ratio_known_case():
    # Constant positive daily return -> zero volatility -> function returns 0 by convention.
    returns = np.zeros(252)
    assert sharpe_ratio(returns) == 0.0


def test_max_drawdown_simple_path():
    wealth = np.array([1.0, 1.2, 0.9, 1.1, 0.8, 1.3])
    dd = max_drawdown(wealth)
    assert dd == pytest.approx((0.8 - 1.2) / 1.2, abs=1e-9)


def test_var_and_cvar_ordering():
    rng = np.random.default_rng(0)
    returns = rng.normal(0, 0.01, size=5000)
    var95 = historical_var(returns, 0.95)
    cvar95 = conditional_var(returns, 0.95)
    assert cvar95 >= var95 - 1e-6


def test_concentration_measures():
    equal = np.array([0.25, 0.25, 0.25, 0.25])
    concentrated = np.array([0.94, 0.02, 0.02, 0.02])
    assert herfindahl_index(concentrated) > herfindahl_index(equal)
    assert effective_n_holdings(equal) == pytest.approx(4.0)
    assert effective_n_holdings(concentrated) < effective_n_holdings(equal)


def test_turnover_symmetric_and_zero_for_identical():
    a = np.array([0.5, 0.5, 0.0])
    b = np.array([0.0, 0.5, 0.5])
    assert turnover(a, a) == pytest.approx(0.0)
    assert turnover(a, b) == pytest.approx(turnover(b, a))
    assert turnover(a, b) == pytest.approx(0.5)


def test_risk_report_contains_expected_keys(small_price_panel):
    n = small_price_panel.shape[1]
    weights = np.full(n, 1.0 / n)
    daily_returns = small_price_panel.pct_change().dropna()
    report = risk_report(weights, daily_returns, reference_weights=weights)
    for key in (
        "annualized_return", "annualized_volatility", "sharpe_ratio", "max_drawdown",
        "historical_var_95", "conditional_var_95", "herfindahl_index",
        "effective_n_holdings", "n_nonzero_positions", "turnover_vs_reference",
    ):
        assert key in report
