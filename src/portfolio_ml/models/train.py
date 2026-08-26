"""Training/evaluation harness comparing the LSTM and MLR forecasters.

Performs a chronological (no shuffling) train/val/test split of the
PCA-reduced market-state series, trains both models to predict a target
ticker's 30-day forward return, and reports comparable regression and
directional-accuracy metrics on the held-out test split.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from portfolio_ml.models.linear_model import (
    LinearForecastResult,
    predict_linear,
    train_linear_model,
)
from portfolio_ml.models.lstm_model import (
    StackedLSTMForecaster,
    TrainConfig,
    predict_lstm,
    train_lstm,
)


@dataclass
class SplitData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray


def chronological_split(
    X: np.ndarray, y: np.ndarray, train_frac: float = 0.7, val_frac: float = 0.15
) -> SplitData:
    n = X.shape[0]
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    return SplitData(
        X_train=X[:n_train],
        y_train=y[:n_train],
        X_val=X[n_train : n_train + n_val],
        y_val=y[n_train : n_train + n_val],
        X_test=X[n_train + n_val :],
        y_test=y[n_train + n_val :],
    )


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_true - y_pred
    mse = float(np.mean(err**2))
    mae = float(np.mean(np.abs(err)))
    directional_acc = float(np.mean(np.sign(y_true) == np.sign(y_pred)))
    if np.std(y_true) > 0 and np.std(y_pred) > 0:
        ic = float(np.corrcoef(y_true, y_pred)[0, 1])  # information coefficient
    else:
        ic = 0.0
    ss_res = np.sum(err**2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    return {"mse": mse, "mae": mae, "rmse": mse**0.5, "r2": r2, "ic": ic, "directional_accuracy": directional_acc}


@dataclass
class ComparisonResult:
    lstm_model: StackedLSTMForecaster
    lstm_history: dict
    lstm_metrics: dict
    linear_result: LinearForecastResult
    linear_metrics: dict
    seq_len: int = field(default=20)


def run_model_comparison(
    X: np.ndarray,
    y: np.ndarray,
    seq_len: int = 20,
    lstm_config: TrainConfig | None = None,
    ridge_alpha: float = 1.0,
) -> ComparisonResult:
    """Train and evaluate the LSTM and MLR forecasters on identical splits.

    ``X`` is (time x n_features) PCA scores; ``y`` is the aligned forward
    return series for a single target ticker.
    """
    split = chronological_split(X, y)
    lstm_config = lstm_config or TrainConfig(seq_len=seq_len)

    lstm_model, history = train_lstm(
        split.X_train, split.y_train, split.X_val, split.y_val, config=lstm_config
    )
    lstm_pred = predict_lstm(lstm_model, split.X_test, seq_len=lstm_config.seq_len)
    lstm_true = split.y_test[lstm_config.seq_len :]
    lstm_metrics = regression_metrics(lstm_true, lstm_pred)

    linear_result = train_linear_model(split.X_train, split.y_train, seq_len=seq_len, alpha=ridge_alpha)
    linear_pred = predict_linear(linear_result, split.X_test, seq_len=seq_len)
    linear_true = split.y_test[seq_len:]
    linear_metrics = regression_metrics(linear_true, linear_pred)

    return ComparisonResult(
        lstm_model=lstm_model,
        lstm_history=history,
        lstm_metrics=lstm_metrics,
        linear_result=linear_result,
        linear_metrics=linear_metrics,
        seq_len=seq_len,
    )
