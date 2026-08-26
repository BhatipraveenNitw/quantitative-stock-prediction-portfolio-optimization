from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from portfolio_ml.models.linear_model import (
    flatten_windows,
    predict_linear,
    train_linear_model,
)
from portfolio_ml.models.lstm_model import TrainConfig, make_sequences, predict_lstm, train_lstm
from portfolio_ml.models.train import chronological_split, regression_metrics, run_model_comparison


@pytest.fixture(scope="module")
def toy_series():
    rng = np.random.default_rng(0)
    n, n_features = 300, 5
    X = rng.normal(size=(n, n_features))
    true_w = rng.normal(size=n_features)
    # Label at t depends on the *previous* day's features (X[t-1]), so it
    # lines up with how make_sequences/flatten_windows align a window
    # X[i:i+seq_len] (last row X[i+seq_len-1]) with label y[i+seq_len].
    lagged_X = np.vstack([np.zeros((1, n_features)), X[:-1]])
    y = lagged_X @ true_w * 0.01 + rng.normal(scale=0.0005, size=n)
    return X, y


def test_chronological_split_sizes(toy_series):
    X, y = toy_series
    split = chronological_split(X, y, train_frac=0.7, val_frac=0.15)
    assert len(split.X_train) + len(split.X_val) + len(split.X_test) == len(X)
    assert len(split.X_train) == int(len(X) * 0.7)


def test_make_sequences_shapes(toy_series):
    X, y = toy_series
    seq_len = 10
    X_seq, y_seq = make_sequences(X, y, seq_len)
    assert X_seq.shape == (len(X) - seq_len, seq_len, X.shape[1])
    assert y_seq.shape == (len(X) - seq_len,)


def test_flatten_windows_shape(toy_series):
    X, y = toy_series
    seq_len = 10
    Xw = flatten_windows(X, seq_len)
    assert Xw.shape == (len(X) - seq_len, seq_len * X.shape[1])


def test_linear_model_fits_and_predicts(toy_series):
    X, y = toy_series
    seq_len = 10
    result = train_linear_model(X, y, seq_len=seq_len, alpha=0.0)
    preds = predict_linear(result, X, seq_len=seq_len)
    assert preds.shape == (len(X) - seq_len,)
    # Should recover the (near-)linear relationship reasonably well in-sample.
    true = y[seq_len:]
    assert np.corrcoef(true, preds)[0, 1] > 0.5


def test_lstm_trains_and_predicts(toy_series):
    X, y = toy_series
    config = TrainConfig(seq_len=10, hidden_size=8, num_layers=2, epochs=3, batch_size=32, patience=2)
    n_train = 200
    model, history = train_lstm(
        X[:n_train], y[:n_train], X[n_train:250], y[n_train:250], config=config
    )
    assert "val_loss" in history and len(history["val_loss"]) > 0
    preds = predict_lstm(model, X[250:], seq_len=config.seq_len)
    assert preds.shape == (len(X[250:]) - config.seq_len,)


def test_regression_metrics_perfect_prediction():
    y = np.array([0.1, -0.2, 0.3, 0.0])
    metrics = regression_metrics(y, y.copy())
    assert metrics["mse"] == pytest.approx(0.0, abs=1e-12)
    assert metrics["r2"] == pytest.approx(1.0, abs=1e-9)
    assert metrics["directional_accuracy"] == pytest.approx(1.0)


def test_run_model_comparison_end_to_end(toy_series):
    X, y = toy_series
    config = TrainConfig(seq_len=8, hidden_size=8, num_layers=2, epochs=3, batch_size=32, patience=2)
    result = run_model_comparison(X, y, seq_len=8, lstm_config=config)
    for metrics in (result.lstm_metrics, result.linear_metrics):
        for key in ("mse", "mae", "rmse", "r2", "ic", "directional_accuracy"):
            assert key in metrics
            assert np.isfinite(metrics[key])
