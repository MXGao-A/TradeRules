"""Static US ticker lists for the optional Yahoo Finance runs.

The lists are adapted from ``finrl/config_tickers.py`` in FinRL
(https://github.com/AI4Finance-Foundation/FinRL, MIT License,
Copyright (c) AI4Finance Foundation Inc.), with delisted names removed.

These are (approximately) index memberships at one point in time, applied to
the whole backtest period, so every backtest on them carries survivorship /
look-ahead bias in the choice of universe. The China A-share universes are
not here: they come point-in-time from the Qlib dataset
(:mod:`traderules.qlib_data`).
"""
from __future__ import annotations

# 29 of the 30 Dow Jones Industrial Average members between 2020-08 and 2024-02
# (DOW is not in the list).
DOW_30_TICKER = [
    "AXP",
    "AMGN",
    "AAPL",
    "BA",
    "CAT",
    "CSCO",
    "CVX",
    "GS",
    "HD",
    "HON",
    "IBM",
    "INTC",
    "JNJ",
    "KO",
    "JPM",
    "MCD",
    "MMM",
    "MRK",
    "MSFT",
    "NKE",
    "PG",
    "TRV",
    "UNH",
    "CRM",
    "VZ",
    "V",
    "WBA",
    "WMT",
    "DIS",
]

# Nasdaq 100 constituents current (updated to remove delisted tickers)
NAS_100_TICKER = [
    "AMGN",
    "AAPL",
    "AMAT",
    "INTC",
    "PCAR",
    "PAYX",
    "MSFT",
    "ADBE",
    "CSCO",
    # "XLNX", # Delisted
    "QCOM",
    "COST",
    "SBUX",
    # "FISV", # Delisted
    # "CTXS", # Delisted
    "INTU",
    "AMZN",
    "EBAY",
    "BIIB",
    "CHKP",
    "GILD",
    # "NLOK", # Delisted
    "CMCSA",
    "FAST",
    "ADSK",
    "CTSH",
    "NVDA",
    "GOOGL",
    "ISRG",
    "VRTX",
    "HSIC",
    "BIDU",
    # "ATVI", # Delisted
    "ADP",
    "ROST",
    "ORLY",
    # "CERN", # Delisted
    "BKNG",
    # "MYL", # Delisted
    "MU",
    "DLTR",
    # "ALXN", # Delisted
    "SIRI",
    "MNST",
    "AVGO",
    "TXN",
    "MDLZ",
    "META", # Renamed from FB
    "ADI",
    "WDC",
    "REGN",
    "LBTYK",
    "VRSK",
    "NFLX",
    "TSLA",
    "CHTR",
    "MAR",
    "ILMN",
    "LRCX",
    "EA",
    "AAL",
    "WBA",
    "KHC",
    "BMRN",
    "JD",
    "SWKS",
    "INCY",
    "PYPL",
    "CDW",
    "FOXA",
    # "MXIM", # Delisted
    "TMUS",
    "EXPE",
    "TCOM",
    "ULTA",
    "CSX",
    "NTES",
    "MCHP",
    "CTAS",
    "KLAC",
    "HAS",
    "JBHT",
    "IDXX",
    "WYNN",
    "MELI",
    "ALGN",
    "CDNS",
    "WDAY",
    "SNPS",
    "ASML",
    "TTWO",
    "PEP",
    "NXPI",
    "XEL",
    "AMD",
    "NTAP",
    "VRSN",
    "LULU",
    # "WLTW", # Delisted
    "UAL",
]

# name -> list of Yahoo Finance tickers
UNIVERSES = {
    "DOW30": [t for t in DOW_30_TICKER if t.strip()],
    "NASDAQ100": [t for t in NAS_100_TICKER if t.strip()],
}

# Evaluation periods of the author's original (April 2025) Yahoo runs.
DEFAULT_PERIODS = {
    "DOW30": ("2023-01-01", "2024-12-31"),
    "NASDAQ100": ("2022-04-01", "2024-12-31"),
}
