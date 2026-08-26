"""S&P 500 equity universe used by the pipeline.

The full list below is a curated set of large-, mid- and mega-cap S&P 500
constituents spanning all eleven GICS sectors. ``SP500_UNIVERSE`` is sliced
to the first ``DEFAULT_UNIVERSE_SIZE`` names to reproduce the 382-name
sample used in the original study; callers can request a different size or
pass an explicit ticker list to any pipeline stage.

Ticker membership drifts over time (index reconstitutions, M&A, spin-offs).
This module is a snapshot for research/reproducibility purposes and is not
guaranteed to match the live S&P 500 roster on any given date.
"""

from __future__ import annotations

# A broad, sector-diversified sample of S&P 500 constituents.
SP500_UNIVERSE: list[str] = [
    # Information Technology
    "AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "CRM", "ADBE", "AMD", "CSCO", "ACN",
    "IBM", "INTU", "TXN", "QCOM", "NOW", "AMAT", "MU", "ADI", "LRCX", "KLAC",
    "PANW", "SNPS", "CDNS", "ROP", "FTNT", "APH", "MSI", "ANSS", "TEL", "GLW",
    "HPQ", "TDY", "KEYS", "NTAP", "SWKS", "TER", "ZBRA", "JNPR", "AKAM", "GEN",
    "TRMB", "ON", "STX", "WDC", "FFIV", "QRVO", "EPAM", "CDW", "PTC", "ENPH",
    # Communication Services
    "GOOGL", "GOOG", "META", "NFLX", "DIS", "CMCSA", "T", "VZ", "TMUS", "CHTR",
    "EA", "TTWO", "WBD", "OMC", "IPG", "LYV", "MTCH", "FOXA", "FOX", "NWSA",
    # Consumer Discretionary
    "AMZN", "TSLA", "HD", "MCD", "NKE", "LOW", "SBUX", "TJX", "BKNG", "CMG",
    "MAR", "ORLY", "AZO", "YUM", "ROST", "GM", "F", "HLT", "EBAY", "DHI",
    "LEN", "NVR", "PHM", "GRMN", "APTV", "BBY", "ULTA", "POOL", "RL", "TPR",
    "LVS", "WYNN", "MGM", "CCL", "RCL", "NCLH", "EXPE", "DPZ", "DRI", "KMX",
    # Consumer Staples
    "PG", "KO", "PEP", "COST", "WMT", "PM", "MO", "MDLZ", "CL", "KMB",
    "GIS", "STZ", "KHC", "SYY", "ADM", "HSY", "MKC", "K", "TAP", "CHD",
    "CLX", "TSN", "CAG", "CPB", "SJM", "HRL", "BF.B", "EL", "KR", "KDP",
    # Health Care
    "UNH", "JNJ", "LLY", "ABBV", "MRK", "PFE", "TMO", "ABT", "DHR", "BMY",
    "AMGN", "MDT", "ISRG", "SYK", "GILD", "CVS", "ELV", "VRTX", "REGN", "CI",
    "ZTS", "BSX", "BDX", "HCA", "EW", "IDXX", "A", "IQV", "MRNA", "BIIB",
    "DXCM", "RMD", "MTD", "ALGN", "WAT", "ZBH", "STE", "CAH", "COO", "HOLX",
    # Financials
    "BRK.B", "JPM", "V", "MA", "BAC", "WFC", "GS", "MS", "SPGI", "AXP",
    "BLK", "C", "SCHW", "CB", "PGR", "MMC", "ICE", "AON", "USB", "PNC",
    "TFC", "COF", "AIG", "MET", "TRV", "AFL", "ALL", "MCO", "AJG", "BK",
    "STT", "FITB", "HBAN", "RF", "CFG", "KEY", "NTRS", "SYF", "DFS", "MTB",
    # Industrials
    "GE", "CAT", "RTX", "UNP", "HON", "BA", "DE", "LMT", "UPS", "ADP",
    "ETN", "NOC", "GD", "ITW", "CSX", "NSC", "WM", "EMR", "FDX", "PH",
    "TT", "CARR", "PCAR", "CMI", "JCI", "ROK", "GWW", "OTIS", "IR", "XYL",
    "AME", "FAST", "PAYX", "VRSK", "CTAS", "URI", "DAL", "LUV", "UAL", "PWR",
    # Energy
    "XOM", "CVX", "COP", "SLB", "EOG", "MPC", "PSX", "VLO", "WMB", "OKE",
    "OXY", "HES", "KMI", "BKR", "DVN", "FANG", "TRGP", "CTRA", "EQT", "APA",
    # Materials
    "LIN", "SHW", "APD", "ECL", "FCX", "NEM", "NUE", "DOW", "DD", "PPG",
    "VMC", "MLM", "CTVA", "ALB", "IFF", "LYB", "AVY", "PKG", "IP", "BALL",
    # Utilities
    "NEE", "SO", "DUK", "SRE", "AEP", "D", "EXC", "XEL", "ED", "PEG",
    "WEC", "ES", "AWK", "DTE", "PPL", "AEE", "CMS", "FE", "ATO", "CNP",
    # Real Estate
    "PLD", "AMT", "EQIX", "PSA", "O", "WELL", "SPG", "DLR", "CCI", "VICI",
    "SBAC", "AVB", "EQR", "EXR", "IRM", "MAA", "ESS", "UDR", "CPT", "REG",
    # Additional constituents (mixed sectors) to round out the sample
    "PYPL", "ADSK", "MCHP", "SNAP", "PINS", "DOX", "CTSH", "GEHC", "INCY", "PODD",
    "VTRS", "MOH", "CNC", "UHS", "TECH", "WBA", "BAX", "XRAY", "PNW", "NI",
    "LNT", "EIX", "AES", "NRG", "FSLR", "CEG", "VST", "EVRG", "SWK", "DOV",
    "IEX", "HUBB", "AOS", "NDSN", "ROL", "RSG", "WAB", "EXPD", "CHRW", "JBHT",
    "ODFL", "LDOS", "SAIC", "HII", "TXT", "BWA", "LKQ", "GPC", "MAS", "ALLE",
    "WRB", "L", "GL", "RJF", "IVZ", "BEN", "NDAQ", "CBOE", "MKTX", "FDS",
]

DEFAULT_UNIVERSE_SIZE = 382


def get_universe(size: int = DEFAULT_UNIVERSE_SIZE) -> list[str]:
    """Return the first ``size`` tickers of the curated S&P 500 sample.

    Raises ``ValueError`` if more tickers are requested than are available.
    """
    if size > len(SP500_UNIVERSE):
        raise ValueError(
            f"Requested {size} tickers but only {len(SP500_UNIVERSE)} are "
            "available in SP500_UNIVERSE."
        )
    return SP500_UNIVERSE[:size]
