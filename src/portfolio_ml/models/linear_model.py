"""Multiple Linear Regression forecaster for 30-day forward returns.

Baseline model reproduced/analysed alongside the stacked 2-layer LSTM: an
ordinary (optionally ridge-regularized) multiple linear regression of the
forward return on the same PCA-reduced market-state features, flattened
over the same trailing window used by the LSTM so both models are
evaluated on an identical feature footprint.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge


@dataclass
class LinearForecastResult:
    model: LinearRegression | Ridge
    coef_: np.ndarray
    intercept_: float


def flatten_windows(X: np.ndarray, seq_len: int) -> np.ndarray:
    """Flatten trailing windows of (time x n_features) into MLR input rows."""
    n = X.shape[0]
    if n <= seq_len:
        raise ValueError(f"Need more than seq_len={seq_len} rows, got {n}.")
    return np.stack([X[i : i + seq_len].reshape(-1) for i in range(n - seq_len)])


def train_linear_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seq_len: int,
    alpha: float = 0.0,
) -> LinearForecastResult:
    """Fit Multiple Linear Regression (``alpha=0``) or Ridge (``alpha>0``).

    ``X_train`` is (time x n_features); windows are flattened to match the
    LSTM's use of the same trailing history, then labels are aligned to
    ``y_train[seq_len:]``.
    """
    Xw = flatten_windows(X_train, seq_len)
    yw = y_train[seq_len:]

    model = LinearRegression() if alpha == 0.0 else Ridge(alpha=alpha)
    model.fit(Xw, yw)
    return LinearForecastResult(model=model, coef_=model.coef_, intercept_=model.intercept_)


def predict_linear(result: LinearForecastResult, X: np.ndarray, seq_len: int) -> np.ndarray:
    Xw = flatten_windows(X, seq_len)
    return result.model.predict(Xw)
