from __future__ import annotations

from portfolio_ml.features.engineering import (
    PER_TICKER_FEATURE_NAMES,
    build_feature_matrix,
    n_expected_features,
)


def test_expected_feature_count_matches_resume_scale():
    # 382 tickers x 11 features/ticker = 4,202 -> "4,200+ engineered features"
    assert n_expected_features(382) == 4202
    assert n_expected_features(382) > 4200


def test_feature_matrix_shape_and_no_missing(small_price_panel, small_volume_panel):
    X, y = build_feature_matrix(small_price_panel, small_volume_panel, forward_horizon=30)
    n_tickers = small_price_panel.shape[1]
    assert X.shape[1] == n_tickers * len(PER_TICKER_FEATURE_NAMES)
    assert not X.isna().any().any()
    assert not y.isna().any().any()
    assert list(X.index) == list(y.index)
    assert (X.index <= small_price_panel.index[-31]).all()


def test_feature_columns_are_ticker_qualified(small_price_panel, small_volume_panel):
    X, _ = build_feature_matrix(small_price_panel, small_volume_panel)
    ticker = small_price_panel.columns[0]
    expected_cols = {f"{ticker}__{f}" for f in PER_TICKER_FEATURE_NAMES}
    actual_cols = {c for c in X.columns if c.startswith(f"{ticker}__")}
    assert actual_cols == expected_cols
