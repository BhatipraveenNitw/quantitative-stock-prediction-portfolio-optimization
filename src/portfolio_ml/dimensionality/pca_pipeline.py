"""PCA-based dimensionality reduction over the engineered feature matrix.

Standardizes the ~4,200-column cross-sectional feature matrix and retains
the minimum number of principal components needed to explain a target
fraction (default 95%) of total variance, collapsing redundant per-ticker
technical signals into a compact market-state representation used
downstream by both forecasting models.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


@dataclass
class PCAResult:
    scores: pd.DataFrame           # (dates x n_components) reduced representation
    n_components: int
    explained_variance_ratio: np.ndarray
    cumulative_variance: float
    scaler: StandardScaler
    pca: PCA
    feature_names: list[str]

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Project new (already-aligned) feature rows into the fitted PCA space."""
        X_aligned = X[self.feature_names]
        Z = self.scaler.transform(X_aligned.to_numpy())
        scores = self.pca.transform(Z)
        cols = [f"PC{i + 1}" for i in range(self.n_components)]
        return pd.DataFrame(scores, index=X_aligned.index, columns=cols)


def fit_pca_pipeline(
    X: pd.DataFrame,
    variance_threshold: float = 0.95,
    max_components: int | None = None,
) -> PCAResult:
    """Fit StandardScaler + PCA, retaining components up to ``variance_threshold``.

    Args:
        X: (dates x features) design matrix, no missing values.
        variance_threshold: minimum cumulative explained variance to retain
            (>95% by default, per the study's dimensionality-reduction goal).
        max_components: optional cap on the number of components considered
            when fitting full PCA (defaults to min(n_samples, n_features)).
    """
    if X.isna().any().any():
        raise ValueError("Feature matrix contains NaNs; clean before fitting PCA.")

    scaler = StandardScaler()
    Z = scaler.fit_transform(X.to_numpy())

    n_full = min(Z.shape) if max_components is None else min(max_components, *Z.shape)
    full_pca = PCA(n_components=n_full, svd_solver="full", random_state=0)
    full_pca.fit(Z)

    cum_var = np.cumsum(full_pca.explained_variance_ratio_)
    n_components = int(np.searchsorted(cum_var, variance_threshold) + 1)
    n_components = min(n_components, n_full)

    pca = PCA(n_components=n_components, svd_solver="full", random_state=0)
    scores = pca.fit_transform(Z)

    cols = [f"PC{i + 1}" for i in range(n_components)]
    scores_df = pd.DataFrame(scores, index=X.index, columns=cols)

    return PCAResult(
        scores=scores_df,
        n_components=n_components,
        explained_variance_ratio=pca.explained_variance_ratio_,
        cumulative_variance=float(pca.explained_variance_ratio_.sum()),
        scaler=scaler,
        pca=pca,
        feature_names=list(X.columns),
    )
