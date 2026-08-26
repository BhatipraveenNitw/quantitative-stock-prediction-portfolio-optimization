"""Per-ticker financial feature engineering.

For each ticker we compute a fixed set of technical/statistical features
from its own price and volume history. Stacking these across the full
382-name universe produces the wide cross-sectional design matrix
(382 tickers x 11 features/ticker = 4,202 columns, i.e. "4,200+ engineered
financial features") that feeds the PCA dimensionality-reduction stage.

Per-ticker feature set (11 features):
    ret_1d, ret_5d, ret_10d, ret_21d   - lagged multi-horizon returns
    vol_21d                            - realized volatility (21d rolling std)
    mom_63d                            - 3-month price momentum
    rsi_14                             - 14-day relative strength index
    macd, macd_signal                  - MACD line and signal line
    volume_zscore_21d                  - 21d rolling volume z-score
    bollinger_pct_b                    - position within 20d Bollinger bands
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PER_TICKER_FEATURE_NAMES = [
    "ret_1d",
    "ret_5d",
    "ret_10d",
    "ret_21d",
    "vol_21d",
    "mom_63d",
    "rsi_14",
    "macd",
    "macd_signal",
    "volume_zscore_21d",
    "bollinger_pct_b",
]


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50.0)


def _macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line


def _bollinger_pct_b(close: pd.Series, window: int = 20, n_std: float = 2.0) -> pd.Series:
    mid = close.rolling(window).mean()
    std = close.rolling(window).std()
    upper = mid + n_std * std
    lower = mid - n_std * std
    band_width = (upper - lower).replace(0.0, np.nan)
    pct_b = (close - lower) / band_width
    return pct_b.fillna(0.5)


def compute_ticker_features(close: pd.Series, volume: pd.Series) -> pd.DataFrame:
    """Compute the 11-column feature block for a single ticker."""
    ret_1d = close.pct_change(1)
    macd_line, macd_signal = _macd(close)
    volume_z = (volume - volume.rolling(21).mean()) / volume.rolling(21).std()

    feats = pd.DataFrame(
        {
            "ret_1d": ret_1d,
            "ret_5d": close.pct_change(5),
            "ret_10d": close.pct_change(10),
            "ret_21d": close.pct_change(21),
            "vol_21d": ret_1d.rolling(21).std(),
            "mom_63d": close.pct_change(63),
            "rsi_14": _rsi(close, 14),
            "macd": macd_line,
            "macd_signal": macd_signal,
            "volume_zscore_21d": volume_z,
            "bollinger_pct_b": _bollinger_pct_b(close),
        }
    )
    return feats


def build_feature_matrix(
    price_panel: pd.DataFrame,
    volume_panel: pd.DataFrame,
    forward_horizon: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the full cross-sectional feature matrix and forward-return labels.

    Returns:
        X: DataFrame indexed by date, columns = MultiIndex(ticker, feature)
           flattened to "TICKER__feature" strings, one row per trading day
           for which the full trailing window is available.
        y: DataFrame indexed by date, columns = tickers; y[date, ticker] is
           the ticker's forward ``forward_horizon``-day return realized
           starting at ``date``.
    """
    tickers = list(price_panel.columns)
    blocks = []
    for ticker in tickers:
        block = compute_ticker_features(price_panel[ticker], volume_panel[ticker])
        block.columns = [f"{ticker}__{c}" for c in block.columns]
        blocks.append(block)
    X = pd.concat(blocks, axis=1)

    forward_returns = price_panel.shift(-forward_horizon) / price_panel - 1.0
    y = forward_returns

    # Drop rows without a full trailing feature window or a realized label.
    valid = X.notna().all(axis=1) & y.notna().all(axis=1)
    return X.loc[valid], y.loc[valid]


def n_expected_features(n_tickers: int) -> int:
    return n_tickers * len(PER_TICKER_FEATURE_NAMES)
