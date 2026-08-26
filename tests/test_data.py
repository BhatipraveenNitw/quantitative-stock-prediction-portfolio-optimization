from __future__ import annotations

import numpy as np

from portfolio_ml.data.universe import DEFAULT_UNIVERSE_SIZE, get_universe
from portfolio_ml.data.synthetic import generate_price_panel, generate_volume_panel


def test_universe_size_and_uniqueness():
    tickers = get_universe(DEFAULT_UNIVERSE_SIZE)
    assert len(tickers) == DEFAULT_UNIVERSE_SIZE
    assert len(set(tickers)) == DEFAULT_UNIVERSE_SIZE


def test_universe_custom_size():
    assert len(get_universe(50)) == 50


def test_price_panel_shape_and_positivity(small_price_panel):
    assert small_price_panel.shape == (400, 8)
    assert (small_price_panel > 0).all().all()


def test_price_panel_deterministic():
    p1 = generate_price_panel(["A", "B"], n_days=100, seed=7)
    p2 = generate_price_panel(["A", "B"], n_days=100, seed=7)
    np.testing.assert_allclose(p1.to_numpy(), p2.to_numpy())


def test_volume_panel_aligned_and_positive(small_price_panel, small_volume_panel):
    assert small_volume_panel.shape == small_price_panel.shape
    assert (small_volume_panel.index == small_price_panel.index).all()
    assert (small_volume_panel >= 0).all().all()
