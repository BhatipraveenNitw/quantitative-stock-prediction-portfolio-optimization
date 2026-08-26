from __future__ import annotations

import numpy as np
import pandas as pd

from portfolio_ml.dimensionality.pca_pipeline import fit_pca_pipeline
from portfolio_ml.features.engineering import build_feature_matrix


def test_pca_retains_target_variance(small_price_panel, small_volume_panel):
    X, _ = build_feature_matrix(small_price_panel, small_volume_panel)
    result = fit_pca_pipeline(X, variance_threshold=0.95)
    assert result.cumulative_variance >= 0.95 - 1e-9
    assert result.n_components <= X.shape[1]
    assert result.scores.shape == (X.shape[0], result.n_components)


def test_pca_rejects_nans():
    X = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [1.0, 2.0, 3.0]})
    try:
        fit_pca_pipeline(X)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_pca_transform_matches_fit_scores(small_price_panel, small_volume_panel):
    X, _ = build_feature_matrix(small_price_panel, small_volume_panel)
    result = fit_pca_pipeline(X, variance_threshold=0.90)
    reprojected = result.transform(X)
    np.testing.assert_allclose(
        reprojected.to_numpy(), result.scores.to_numpy(), atol=1e-8
    )


def test_lower_threshold_uses_fewer_or_equal_components(small_price_panel, small_volume_panel):
    X, _ = build_feature_matrix(small_price_panel, small_volume_panel)
    low = fit_pca_pipeline(X, variance_threshold=0.60)
    high = fit_pca_pipeline(X, variance_threshold=0.95)
    assert low.n_components <= high.n_components
