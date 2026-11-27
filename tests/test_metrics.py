import numpy as np
import pytest

from traderules import metrics as m


def test_total_and_annualized_return():
    pv = np.linspace(1.0, 2.0, 253)            # doubles over 252 periods
    assert m.total_return(pv) == pytest.approx(1.0)
    assert m.annualized_return(pv) == pytest.approx(1.0)
    # 21% over two years of daily data -> 10% a year
    pv = np.array([1.0] + [1.21 ** (t / 504) for t in range(1, 505)])
    assert m.annualized_return(pv) == pytest.approx(0.10)


def test_max_drawdown_is_relative_to_the_running_peak():
    pv = np.array([1.0, 1.2, 0.9, 1.5, 1.2])
    # 1.2 -> 0.9 is a 25% loss; 1.5 -> 1.2 is 20%
    assert m.max_drawdown(pv) == pytest.approx(0.25)
    # the formula in the original script (largest absolute drop / global peak) gave 0.3 / 1.5 = 20%
    old = np.max(np.maximum.accumulate(pv) - pv) / np.max(pv)
    assert old == pytest.approx(0.20)
    assert m.max_drawdown(np.array([1.0, 1.1, 1.2])) == 0.0


def test_sharpe_and_volatility():
    r = np.array([0.01, -0.02, 0.03, 0.00, 0.015])
    pv = np.concatenate([[1.0], np.cumprod(1 + r)])
    assert np.allclose(m.period_returns(pv), r)
    assert m.annualized_volatility(pv) == pytest.approx(np.std(r, ddof=1) * np.sqrt(252))
    assert m.sharpe_ratio(pv) == pytest.approx(np.mean(r) / np.std(r, ddof=1) * np.sqrt(252))
    assert m.sharpe_ratio(np.ones(10)) == 0.0   # zero volatility


def test_calmar():
    pv = np.array([1.0, 1.2, 0.9, 1.5, 1.2])
    assert m.calmar_ratio(pv) == pytest.approx(m.annualized_return(pv) / 0.25)
    assert m.calmar_ratio(np.array([1.0, 1.1, 1.2])) == 0.0
    out = m.performance_metrics(pv)
    assert set(out) == {"total_return", "annualized_return", "annualized_volatility",
                        "sharpe_ratio", "max_drawdown", "calmar_ratio"}
