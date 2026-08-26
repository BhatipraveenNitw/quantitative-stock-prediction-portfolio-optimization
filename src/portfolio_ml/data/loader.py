"""Optional real-market data loader (yfinance-based).

Not required to run the pipeline (see ``synthetic.py`` for the default,
offline, reproducible data source). This module mirrors the same interface
so real data can be dropped in for live research:

    df = load_price_panel(tickers, start="2018-01-01", end="2024-12-31")

Requires the optional ``yfinance`` dependency (``pip install yfinance``).
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def load_price_panel(
    tickers: list[str],
    start: str,
    end: str | None = None,
    field: str = "Adj Close",
) -> pd.DataFrame:
    """Download a (dates x tickers) adjusted-close panel via yfinance.

    Tickers that fail to download (delisted, rate-limited, no data in
    range) are dropped with a warning rather than failing the whole call,
    since the study explicitly re-runs the pipeline against independently
    sourced data to validate results obtained on the synthetic panel.
    """
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "yfinance is required for real-market data loading. "
            "Install it with `pip install yfinance`."
        ) from exc

    raw = yf.download(
        tickers, start=start, end=end, auto_adjust=False, progress=False, group_by="ticker"
    )

    frames = {}
    for ticker in tickers:
        try:
            series = raw[ticker][field] if isinstance(raw.columns, pd.MultiIndex) else raw[field]
            if series.dropna().empty:
                logger.warning("No data returned for %s; dropping.", ticker)
                continue
            frames[ticker] = series
        except (KeyError, TypeError):
            logger.warning("Failed to parse data for %s; dropping.", ticker)

    if not frames:
        raise RuntimeError("No tickers successfully downloaded.")

    panel = pd.DataFrame(frames).sort_index()
    return panel.ffill().dropna(how="all")
