from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio_ml.data.synthetic import generate_price_panel, generate_volume_panel

SMALL_UNIVERSE = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH"]


@pytest.fixture(scope="session")
def small_price_panel() -> pd.DataFrame:
    return generate_price_panel(SMALL_UNIVERSE, n_days=400, seed=1)


@pytest.fixture(scope="session")
def small_volume_panel(small_price_panel: pd.DataFrame) -> pd.DataFrame:
    return generate_volume_panel(small_price_panel, seed=2)
