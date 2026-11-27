import numpy as np
import pytest

from pgportfolio.tdagent.tdagent import TDAgent
from pgportfolio.tdagent.algorithms.crp import CRP
from pgportfolio.tdagent.algorithms.ubah import UBAH
from traderules.data import make_synthetic_prices, price_relatives
from traderules.engine import (ALGORITHMS, DEFAULT_ALGORITHMS, InvalidWeights, make_algorithm,
                               run_all, run_backtest)

# one warm-up period, then three traded periods
TOY = np.array([[1.0, 1.0],
                [2.0, 0.5],
                [0.5, 2.0],
                [2.0, 1.0]])


def panel(n_assets=8, n_days=90, seed=7, reversion=0.0):
    return price_relatives(make_synthetic_prices(n_assets, n_days, seed, reversion)).values


def test_crp_and_ubah_by_hand():
    crp = run_backtest(CRP(), TOY, window=1)
    # equal weights every period: 1.25 * 1.25 * 1.5
    assert np.allclose(crp.portfolio_values, [1.0, 1.25, 1.5625, 2.34375])
    assert np.allclose(crp.weights, 0.5)

    ubah = run_backtest(UBAH(), TOY, window=1)
    # half the money in each asset, never touched: 0.5 * cumprod(asset 1) + 0.5 * cumprod(asset 2)
    assert np.allclose(ubah.portfolio_values, [1.0, 1.25, 1.0, 1.5])
    assert np.allclose(ubah.weights, [[0.5, 0.5], [0.8, 0.2], [0.5, 0.5]])


def test_transaction_costs_by_hand():
    cost = 0.01                                              # 100 bps
    ubah = run_backtest(UBAH(), TOY, window=1, cost_bps=100)
    # buys once (turnover 1), then holds
    assert np.allclose(ubah.turnover, [1.0, 0.0, 0.0])
    assert np.allclose(ubah.portfolio_values, np.array([1.0, 1.25, 1.0, 1.5]) * [1, 1 - cost, 1 - cost, 1 - cost])

    crp = run_backtest(CRP(), TOY, window=1, cost_bps=100)
    # after (2, 0.5) the weights drift to (0.8, 0.2): rebalancing trades 0.3 + 0.3;
    # after (0.5, 2) they drift to (0.2, 0.8): again 0.6
    assert np.allclose(crp.turnover, [1.0, 0.6, 0.6])
    expected = np.cumprod([1.0, (1 - cost) * 1.25, (1 - 0.6 * cost) * 1.25, (1 - 0.6 * cost) * 1.5])
    assert np.allclose(crp.portfolio_values, expected)


@pytest.mark.parametrize("name", DEFAULT_ALGORITHMS)
def test_weights_are_long_only_portfolios(name):
    rel = panel()
    np.random.seed(0)
    res = run_backtest(make_algorithm(name, rel), rel, name=name)
    assert res.weights.shape == (rel.shape[0] - 10, rel.shape[1])
    assert np.all(res.weights >= 0)
    assert np.allclose(res.weights.sum(axis=1), 1.0)
    assert np.all(np.isfinite(res.portfolio_values)) and np.all(res.portfolio_values > 0)


@pytest.mark.parametrize("name", ["BK", "CORNK", "CORNU"])
def test_slow_pattern_matching_rules_run(name):
    rel = panel(n_assets=4, n_days=30)
    res = run_backtest(make_algorithm(name, rel), rel, name=name)
    assert np.all(res.weights >= 0) and np.allclose(res.weights.sum(axis=1), 1.0)


@pytest.mark.parametrize("name", [n for n in DEFAULT_ALGORITHMS if not ALGORITHMS[n].hindsight])
def test_no_look_ahead(name):
    """Weights for period t must not change when prices from t onwards change."""
    rel = panel()
    cut = 50                                                  # first period with different data
    other = rel.copy()
    other[cut:] = panel(seed=99)[cut:]

    np.random.seed(0)
    a = run_backtest(make_algorithm(name, rel), rel, name=name)
    np.random.seed(0)
    b = run_backtest(make_algorithm(name, other), other, name=name)
    n_same = cut - 10 + 1          # decisions for periods 10..cut only use relatives[:cut]
    assert np.allclose(a.weights[:n_same], b.weights[:n_same], atol=1e-12)
    assert np.allclose(a.portfolio_values[:n_same], b.portfolio_values[:n_same])
    assert not np.allclose(a.portfolio_values[-1], b.portfolio_values[-1])


def test_hindsight_benchmarks():
    rel = panel(n_days=200)
    results, failures = run_all(rel, ["CRP", "UBAH", "BEST", "BCRP"], verbose=False)
    assert not failures
    final = {k: v.portfolio_values[-1] for k, v in results.items()}
    best_asset = np.prod(rel[10:], axis=0).max()
    assert final["BEST"] == pytest.approx(best_asset)
    assert final["BCRP"] >= final["BEST"] - 1e-9             # one-hot portfolios are CRPs too
    assert final["BCRP"] >= final["CRP"]
    assert final["UBAH"] == pytest.approx(np.prod(rel[10:], axis=0).mean())


def test_mean_reversion_rules_find_a_planted_signal():
    """On a panel with strong idiosyncratic mean reversion every follow-the-loser
    rule should beat equal-weight rebalancing; on that panel CRP also beats UBAH."""
    rel = panel(n_assets=10, n_days=400, seed=1, reversion=0.3)
    names = ["CRP", "UBAH"] + [n for n, s in ALGORITHMS.items() if s.family == "Follow-the-loser"]
    results, failures = run_all(rel, names, verbose=False)
    assert not failures
    crp = results["CRP"].portfolio_values[-1]
    assert crp > results["UBAH"].portfolio_values[-1]
    for name in names[2:]:
        assert results[name].portfolio_values[-1] > 1.5 * crp, name


def test_previously_degenerate_rules_are_not_equal_weight():
    """SP, CWMR_VAR and MinVar used to coincide with CRP (README, "Bugs fixed")."""
    rel = panel(n_assets=5, n_days=300, seed=3)
    results, failures = run_all(rel, ["CRP", "SP", "CWMR_VAR", "CWMR_STD", "RMR", "MinVar"], verbose=False)
    assert not failures
    for name in ["SP", "CWMR_VAR", "CWMR_STD", "RMR", "MinVar"]:
        assert np.abs(results[name].weights - 0.2).max() > 0.01, name


def test_min_variance_reduces_realised_volatility():
    rng = np.random.default_rng(0)
    vols = np.array([0.005, 0.01, 0.02, 0.03, 0.04])
    rel = np.exp(rng.normal(0.0, vols, size=(600, 5)))
    results, _ = run_all(rel, ["CRP", "MinVar"], verbose=False)
    vol = {k: np.std(np.diff(np.log(v.portfolio_values))) for k, v in results.items()}
    assert vol["MinVar"] < 0.6 * vol["CRP"]
    # most of the weight ends up in the two quietest assets
    assert results["MinVar"].weights[100:, :2].sum(axis=1).mean() > 0.8


class Broken(TDAgent):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def decide_by_history(self, x, last_b):
        n = x.shape[1]
        if self.mode == "raise":
            raise RuntimeError("boom")
        if self.mode == "nan":
            return np.full(n, np.nan)
        if self.mode == "short":
            return np.array([1.5, -0.5] + [0.0] * (n - 2))
        return np.ones(n)                                      # sums to n


@pytest.mark.parametrize("mode,error", [("raise", RuntimeError), ("nan", InvalidWeights),
                                        ("short", InvalidWeights), ("sum", InvalidWeights)])
def test_a_failing_rule_is_an_error_not_a_default_portfolio(mode, error):
    with pytest.raises(error):
        run_backtest(Broken(mode), panel(n_days=30))


def test_run_all_reports_failures(monkeypatch):
    from traderules import engine
    monkeypatch.setitem(engine.ALGORITHMS, "BROKEN", engine.AlgoSpec(Broken, {"mode": "raise"}, "Test"))
    results, failures = run_all(panel(n_days=30), ["CRP", "BROKEN"], verbose=False)
    assert list(results) == ["CRP"]
    assert "boom" in failures["BROKEN"]


@pytest.mark.parametrize("delay", [0, 1, 2])
def test_ubah_never_rebalances_whatever_the_delay(delay):
    """Regression: with delay >= 1 UBAH used to rebalance every day to weights
    that had drifted with stale prices."""
    rel = panel(n_days=120)
    res = run_backtest(UBAH(), rel, delay=delay, cost_bps=10)
    assert res.turnover[0] == pytest.approx(1.0)
    assert np.allclose(res.turnover[1:], 0.0, atol=1e-12)
    start = 10 + delay
    gross = np.prod(rel[start:], axis=0).mean()       # equal money in each asset, untouched
    assert res.portfolio_values[-1] == pytest.approx(gross * (1 - 1e-3))


def test_delay_shifts_the_decision_sequence():
    """With delay d the rule sees exactly the inputs it would see with delay 0,
    d periods later."""
    rel = panel(n_days=80)
    from pgportfolio.tdagent.algorithms.olmar import OLMAR
    a = run_backtest(OLMAR(window=5, eps=10), rel, delay=0, start=12)
    b = run_backtest(OLMAR(window=5, eps=10), rel, delay=1, start=13)
    # a.weights[i] is held over period 12+i, b.weights[i] over 13+i, from the same inputs
    assert np.allclose(a.weights[:-1], b.weights)


def test_anticor_moves_wealth_from_winner_to_correlated_loser():
    """Hand-made example for one Anticor_w step: asset 0 beat asset 1 in the
    recent window and its earlier window is positively correlated with asset
    1's recent window, so weight flows 0 -> 1 and never to the asset itself."""
    from pgportfolio.tdagent.algorithms.anticor1 import anticor_update
    w = 3
    lx1 = np.array([[0.01, 0.00], [0.03, 0.00], [0.02, 0.00]])     # asset 0, earlier window
    lx2 = np.array([[0.05, -0.02], [0.06, 0.00], [0.07, -0.01]])   # asset 0 beats asset 1 recently
    data = np.exp(np.vstack([lx1, lx2]))
    b = anticor_update(data, np.array([0.5, 0.5]), w)
    assert b[1] > 0.5 and b.sum() == pytest.approx(1.0)
    # equal recent means: no claim either way (a self-claim used to be counted too)
    flat = np.exp(np.vstack([lx1, np.array([[0.01, 0.02], [0.02, 0.01], [0.0, 0.0]])]))
    flat[3:, 1] = flat[3:, 0]
    assert np.allclose(anticor_update(flat, np.array([0.5, 0.5]), w), [0.5, 0.5])
