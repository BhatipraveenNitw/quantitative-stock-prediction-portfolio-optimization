from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from portfolio_ml.config import PipelineConfig
from portfolio_ml.models.lstm_model import TrainConfig
from portfolio_ml.pipeline import run_pipeline, summarize


def test_pipeline_end_to_end_small_config():
    config = PipelineConfig(
        universe_size=8,
        n_days=400,
        forward_horizon=10,
        pca_variance_threshold=0.90,
        seq_len=8,
        lasso_lambda=0.05,
        random_seed=3,
    )
    # Shrink LSTM training cost for the test while reusing the real pipeline path.
    import portfolio_ml.models.train as train_module

    original = train_module.run_model_comparison

    def fast_comparison(X, y, seq_len=20, lstm_config=None, ridge_alpha=1.0):
        cfg = TrainConfig(seq_len=seq_len, hidden_size=8, num_layers=2, epochs=2, batch_size=16, patience=1)
        return original(X, y, seq_len=seq_len, lstm_config=cfg, ridge_alpha=ridge_alpha)

    train_module.run_model_comparison = fast_comparison
    try:
        import portfolio_ml.pipeline as pipeline_module

        pipeline_module.run_model_comparison = fast_comparison
        results = run_pipeline(config)
    finally:
        train_module.run_model_comparison = original

    assert len(results.tickers) == 8
    assert results.n_features == 8 * 11
    assert results.pca.cumulative_variance >= 0.90 - 1e-9
    assert results.dense_portfolio.weights.sum() == pytest.approx(1.0, abs=1e-3)
    assert results.sparse_portfolio.n_nonzero <= results.dense_portfolio.n_nonzero
    text = summarize(results)
    assert "PCA" in text and "Sharpe" in text
