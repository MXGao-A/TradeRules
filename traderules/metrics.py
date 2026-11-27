"""Performance metrics for a portfolio-value series.

All functions take the wealth curve ``pv`` (``pv[0]`` is the starting wealth,
one entry per period after that) and assume a zero risk-free rate.
"""
from __future__ import annotations

import numpy as np

TRADING_DAYS = 252


def period_returns(pv: np.ndarray) -> np.ndarray:
    """Simple per-period returns ``pv[t] / pv[t-1] - 1``."""
    pv = np.asarray(pv, dtype=float)
    return pv[1:] / pv[:-1] - 1.0


def total_return(pv: np.ndarray) -> float:
    pv = np.asarray(pv, dtype=float)
    return float(pv[-1] / pv[0] - 1.0)


def annualized_return(pv: np.ndarray, periods_per_year: int = TRADING_DAYS) -> float:
    """Geometric annualised return: ``(pv[-1] / pv[0]) ** (periods_per_year / n) - 1``."""
    pv = np.asarray(pv, dtype=float)
    n = len(pv) - 1
    if n <= 0:
        return 0.0
    growth = pv[-1] / pv[0]
    if growth <= 0:
        return -1.0
    return float(growth ** (periods_per_year / n) - 1.0)


def annualized_volatility(pv: np.ndarray, periods_per_year: int = TRADING_DAYS) -> float:
    r = period_returns(pv)
    if len(r) < 2:
        return 0.0
    return float(np.std(r, ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(pv: np.ndarray, periods_per_year: int = TRADING_DAYS) -> float:
    """Annualised Sharpe ratio of simple returns: ``mean / std * sqrt(periods_per_year)``."""
    r = period_returns(pv)
    if len(r) < 2:
        return 0.0
    sd = np.std(r, ddof=1)
    if sd <= 0:
        return 0.0
    return float(np.mean(r) / sd * np.sqrt(periods_per_year))


def drawdown_series(pv: np.ndarray) -> np.ndarray:
    """Relative drawdown from the running peak, ``1 - pv[t] / max(pv[:t+1])``."""
    pv = np.asarray(pv, dtype=float)
    return 1.0 - pv / np.maximum.accumulate(pv)


def max_drawdown(pv: np.ndarray) -> float:
    """Largest peak-to-trough loss as a fraction of the peak it fell from."""
    return float(np.max(drawdown_series(pv)))


def calmar_ratio(pv: np.ndarray, periods_per_year: int = TRADING_DAYS) -> float:
    """Annualised return divided by maximum drawdown (0 if there is no drawdown)."""
    mdd = max_drawdown(pv)
    if mdd <= 0:
        return 0.0
    return float(annualized_return(pv, periods_per_year) / mdd)


def performance_metrics(pv: np.ndarray, periods_per_year: int = TRADING_DAYS) -> dict:
    return {
        "total_return": total_return(pv),
        "annualized_return": annualized_return(pv, periods_per_year),
        "annualized_volatility": annualized_volatility(pv, periods_per_year),
        "sharpe_ratio": sharpe_ratio(pv, periods_per_year),
        "max_drawdown": max_drawdown(pv),
        "calmar_ratio": calmar_ratio(pv, periods_per_year),
    }
