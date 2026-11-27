"""Price panels: Yahoo Finance download, CSV cache, and a synthetic generator.

A price panel is a ``pandas.DataFrame`` of adjusted closes, indexed by date,
one column per asset.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
CACHE_DIR = os.path.join(REPO_ROOT, "data", "cache")
SYNTHETIC_PANEL = os.path.join(REPO_ROOT, "data", "synthetic_panel.csv")


# --------------------------------------------------------------------------- CSV

def load_price_csv(path: str) -> pd.DataFrame:
    """Read a wide CSV (first column = date, other columns = assets)."""
    prices = pd.read_csv(path, index_col=0, parse_dates=True)
    return prices.sort_index().astype(float)


def save_price_csv(prices: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    prices.to_csv(path, index_label="date", float_format="%.6g")


# ------------------------------------------------------------------------- Yahoo

def download_yahoo_prices(tickers, start_date, end_date, interval="1d") -> pd.DataFrame:
    """Download split- and dividend-adjusted closes from Yahoo Finance.

    Tickers that return no data are dropped with a message. Needs network
    access and the ``yfinance`` package.
    """
    import yfinance as yf  # imported here so the offline paths do not need it

    closes = {}
    for ticker in tickers:
        try:
            df = yf.download(ticker, start=start_date, end=end_date, interval=interval,
                             auto_adjust=True, progress=False)
        except Exception as exc:  # network / symbol errors are reported, not fatal
            print(f"  {ticker}: download failed ({exc})")
            continue
        if df is None or df.empty or "Close" not in df.columns:
            print(f"  {ticker}: no data")
            continue
        closes[ticker] = pd.Series(np.asarray(df["Close"]).reshape(-1), index=df.index)

    if not closes:
        raise ValueError("No data was downloaded for any ticker")
    return pd.DataFrame(closes).sort_index()


def get_yahoo_panel(name, tickers, start_date, end_date, refresh=False) -> pd.DataFrame:
    """Yahoo panel with an on-disk cache in ``data/cache/`` (git-ignored)."""
    path = os.path.join(CACHE_DIR, f"{name}_{start_date}_{end_date}.csv")
    if os.path.exists(path) and not refresh:
        print(f"Using cached prices: {path}")
        return load_price_csv(path)
    print(f"Downloading {len(tickers)} tickers from Yahoo Finance ({start_date} to {end_date})")
    prices = download_yahoo_prices(tickers, start_date, end_date)
    save_price_csv(prices, path)
    print(f"Cached prices: {path}")
    return prices


# ----------------------------------------------------------------------- cleaning

def clean_prices(prices: pd.DataFrame, min_coverage: float = 0.95) -> pd.DataFrame:
    """Drop thinly covered assets, forward-fill gaps, and start when every
    remaining asset has a price.

    Forward-filling a missing close gives a price relative of 1 on that day
    (the asset is treated as untraded). Nothing is back-filled, so no price is
    ever replaced by a later one.
    """
    prices = prices.sort_index()
    coverage = prices.notna().mean()
    dropped = list(coverage[coverage < min_coverage].index)
    if dropped:
        print(f"Dropping {len(dropped)} assets with < {min_coverage:.0%} price coverage: {dropped}")
    prices = prices.loc[:, coverage >= min_coverage].ffill().dropna(how="any")
    if prices.shape[0] < 2 or prices.shape[1] < 2:
        raise ValueError(f"Price panel too small after cleaning: {prices.shape}")
    if (prices <= 0).any().any():
        raise ValueError("Non-positive prices in panel")
    return prices


def price_relatives(prices: pd.DataFrame) -> pd.DataFrame:
    """``x[t] = p[t] / p[t-1]``; the first date is lost."""
    return (prices / prices.shift(1)).iloc[1:]


# ---------------------------------------------------------------------- synthetic

def make_synthetic_prices(n_assets: int = 30, n_days: int = 756, seed: int = 20250419,
                          reversion: float = 0.0, start: str = "2022-01-03") -> pd.DataFrame:
    """Simulated daily closes. NOT market data.

    One-factor model in log-returns with fat-tailed shocks::

        r[i, t] = mu[i] + beta[i] * f[t] + e[i, t] - reversion * z[i, t-1]

    where ``f`` is a market factor (about 16% annual volatility), ``e`` is an
    idiosyncratic Student-t(5) shock (15-40% annual volatility per asset) and
    ``z[i, t]`` is the cumulated idiosyncratic log-price. With ``reversion=0``
    (the default) returns are independent over time, so no trading rule has an
    edge by construction. With ``reversion > 0`` the idiosyncratic log-price is
    an AR(1) process pulled back to zero at that rate per day, which plants a
    cross-sectional mean-reversion signal (used in the tests).
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / 252
    beta = rng.uniform(0.6, 1.4, n_assets)
    idio_vol = rng.uniform(0.15, 0.40, n_assets)
    mu = rng.uniform(0.02, 0.10, n_assets) * dt

    def student_t(size):
        # unit-variance t(5)
        return rng.standard_t(5, size) * np.sqrt(3.0 / 5.0)

    factor = 0.05 * dt + 0.16 * np.sqrt(dt) * student_t(n_days)
    shocks = idio_vol * np.sqrt(dt) * student_t((n_days, n_assets))

    log_ret = np.empty((n_days, n_assets))
    z = np.zeros(n_assets)
    for t in range(n_days):
        idio = shocks[t] - reversion * z
        z = z + idio
        log_ret[t] = mu + beta * factor[t] + idio

    log_price = np.vstack([np.zeros(n_assets), np.cumsum(log_ret, axis=0)])
    prices = 100.0 * np.exp(log_price)
    dates = pd.bdate_range(start=start, periods=n_days + 1)
    columns = [f"SYN{i + 1:02d}" for i in range(n_assets)]
    return pd.DataFrame(prices, index=dates, columns=columns)
