"""Reproducible synthetic OHLCV data generator.

Real market data licensing/availability is inconsistent across research
environments, so the default pipeline runs on a synthetic-but-realistic
multi-asset price generator: a single latent market factor plus per-sector
factors plus idiosyncratic noise, combined with a GARCH-like volatility
process. This keeps the full pipeline (feature engineering -> PCA -> model
training -> portfolio optimization) deterministic and runnable offline,
while still exhibiting the stylized facts (volatility clustering, factor
co-movement, fat tails) that the modeling stages are designed to handle.

For live use against real market data, swap this module out for
``portfolio_ml.data.loader`` (yfinance-based) behind the same interface:
``generate_price_panel`` / ``load_price_panel`` both return a
(dates x tickers) DataFrame of adjusted close prices.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

N_SECTORS = 11


def _sector_assignment(n_tickers: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, N_SECTORS, size=n_tickers)


def generate_price_panel(
    tickers: list[str],
    n_days: int = 1512,  # ~6 trading years
    seed: int = 42,
    start: str = "2019-01-02",
) -> pd.DataFrame:
    """Simulate a panel of daily adjusted-close prices for ``tickers``.

    Model:
        r_market_t   ~ AR(1) mean-reverting factor innovation
        r_sector_t   ~ AR(1) per-sector factor innovation
        sigma_t      ~ GARCH(1,1)-like volatility process (per name)
        r_i_t = beta_mkt_i * r_market_t + beta_sec_i * r_sector_{sector(i)}_t
                + sigma_i_t * eps_i_t
        price_i_t = price_i_0 * cumprod(1 + r_i_t)
    """
    rng = np.random.default_rng(seed)
    n = len(tickers)
    sectors = _sector_assignment(n, seed)

    # Market factor: AR(1) around a small positive daily drift.
    mkt = np.zeros(n_days)
    mkt_phi, mkt_mu, mkt_sigma = 0.05, 0.00035, 0.010
    for t in range(1, n_days):
        mkt[t] = mkt_mu + mkt_phi * (mkt[t - 1] - mkt_mu) + rng.normal(0, mkt_sigma)

    # Sector factors: AR(1) around zero drift, layered on the market factor.
    sec = np.zeros((N_SECTORS, n_days))
    for s in range(N_SECTORS):
        phi, sigma = 0.08, 0.006
        for t in range(1, n_days):
            sec[s, t] = phi * sec[s, t - 1] + rng.normal(0, sigma)

    betas_mkt = rng.uniform(0.6, 1.4, size=n)
    betas_sec = rng.uniform(0.2, 0.8, size=n)

    # Per-name GARCH(1,1)-like volatility process.
    omega, alpha, beta = 2.5e-5, 0.08, 0.88
    idio_sigma2 = np.full(n, omega / max(1e-6, (1 - alpha - beta)))
    idio_shock = np.zeros(n)

    prices = np.zeros((n_days, n))
    prices[0] = rng.uniform(20, 400, size=n)

    returns = np.zeros((n_days, n))
    for t in range(1, n_days):
        idio_sigma2 = omega + alpha * idio_shock**2 + beta * idio_sigma2
        idio_sigma = np.sqrt(np.maximum(idio_sigma2, 1e-10))
        eps = rng.standard_t(df=5, size=n) / np.sqrt(5 / 3)  # unit-variance fat tails
        idio_shock = idio_sigma * eps

        r_t = betas_mkt * mkt[t] + betas_sec * sec[sectors, t] + idio_shock
        returns[t] = r_t
        prices[t] = prices[t - 1] * (1 + r_t)

    dates = pd.bdate_range(start=start, periods=n_days)
    return pd.DataFrame(prices, index=dates, columns=tickers)


def generate_volume_panel(
    price_panel: pd.DataFrame, seed: int = 43
) -> pd.DataFrame:
    """Simulate a companion daily volume panel correlated with |returns|."""
    rng = np.random.default_rng(seed)
    rets = price_panel.pct_change().fillna(0.0).to_numpy()
    n_days, n = rets.shape
    base = rng.lognormal(mean=13.5, sigma=0.6, size=n)  # baseline ~ hundreds of k to M
    vol_multiplier = 1.0 + 6.0 * np.abs(rets)
    noise = rng.lognormal(mean=0.0, sigma=0.25, size=(n_days, n))
    volumes = base[None, :] * vol_multiplier * noise
    return pd.DataFrame(
        volumes.astype(np.int64), index=price_panel.index, columns=price_panel.columns
    )
