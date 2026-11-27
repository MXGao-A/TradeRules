"""Backtest loop and algorithm registry.

Timing convention
-----------------
``relatives[t] = price[t] / price[t-1]``: holding a portfolio over period
``t`` means buying it at the close of ``t-1`` and earning ``relatives[t]``.

With ``delay=0`` the weights held over period ``t`` are computed from
``relatives[:t]``, i.e. from information up to the close of ``t-1`` -- the
same close at which they are traded. This is the convention of the online
portfolio-selection literature, but it assumes the signal can be computed and
executed at one and the same closing price.

With ``delay=1`` (the default of the real-data runs) the weights held over
period ``t`` use only ``relatives[:t-1]`` (information up to the close of
``t-2``); they are traded at the close of ``t-1``, one full day after the
last price they depend on.

Tradability (optional)
----------------------
``members[t]`` and ``traded[t]`` are boolean ``(T, N)`` masks for the
trading day ``t-1`` on which the period-``t`` portfolio is set up:

* an asset that did not trade that day (suspended, or not listed yet) cannot
  be bought or sold: its weight stays at the drifted weight;
* an asset that traded but is not an index member can only be sold: its
  target weight is 0;
* the rule's weights on the remaining assets are rescaled to fill what is
  left. If the rule puts nothing on them, the old book is kept unchanged
  (equal weights on the first day); such periods are counted in
  ``BacktestResult.n_fallback``.

Transaction costs
-----------------
A proportional cost ``c`` (``cost_bps`` / 1e4) is charged on turnover, the
traded fraction of wealth ``sum(|b_t - b_drift|)`` (buys plus sells), where
``b_drift`` are the previous weights after the price move (all cash before
the first trade)::

    wealth[t] = wealth[t-1] * (1 - c * turnover[t]) * (b[t] . relatives[t])

This is the usual first-order approximation; the algorithms themselves do not
see the cost.
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from pgportfolio.tdagent.algorithms.anticor1 import ANTICOR1
from pgportfolio.tdagent.algorithms.anticor2 import ANTICOR2
from pgportfolio.tdagent.algorithms.bcrp import BCRP
from pgportfolio.tdagent.algorithms.best import BEST
from pgportfolio.tdagent.algorithms.bk import BK
from pgportfolio.tdagent.algorithms.cornk import CORNK
from pgportfolio.tdagent.algorithms.cornu import CORNU
from pgportfolio.tdagent.algorithms.crp import CRP
from pgportfolio.tdagent.algorithms.cwmr_std import CWMR_STD
from pgportfolio.tdagent.algorithms.cwmr_var import CWMR_VAR
from pgportfolio.tdagent.algorithms.eg import EG
from pgportfolio.tdagent.algorithms.m0 import M0
from pgportfolio.tdagent.algorithms.min_var import MinVar
from pgportfolio.tdagent.algorithms.olmar import OLMAR
from pgportfolio.tdagent.algorithms.olmar2 import OLMAR2
from pgportfolio.tdagent.algorithms.ons import ONS
from pgportfolio.tdagent.algorithms.pamr import PAMR
from pgportfolio.tdagent.algorithms.rmr import RMR
from pgportfolio.tdagent.algorithms.sp import SP
from pgportfolio.tdagent.algorithms.ubah import UBAH
from pgportfolio.tdagent.algorithms.up import UP
from pgportfolio.tdagent.algorithms.wmamr import WMAMR

WEIGHT_TOL = 1e-6


@dataclass(frozen=True)
class AlgoSpec:
    cls: type
    params: dict
    family: str
    hindsight: bool = False   # needs the evaluation-period data up front; not tradable
    slow: bool = False        # left out of the default run


# Families follow the survey of Li and Hoi (2014).
ALGORITHMS = {
    # benchmarks
    "UBAH": AlgoSpec(UBAH, {}, "Benchmark"),
    "CRP": AlgoSpec(CRP, {}, "Benchmark"),
    "BEST": AlgoSpec(BEST, {}, "Benchmark", hindsight=True),
    "BCRP": AlgoSpec(BCRP, {}, "Benchmark", hindsight=True),
    # follow-the-winner
    "UP": AlgoSpec(UP, {}, "Follow-the-winner"),
    "EG": AlgoSpec(EG, {}, "Follow-the-winner"),
    "ONS": AlgoSpec(ONS, {}, "Follow-the-winner"),
    "SP": AlgoSpec(SP, {}, "Follow-the-winner"),
    "M0": AlgoSpec(M0, {}, "Follow-the-winner"),
    # follow-the-loser (mean reversion)
    "ANTICOR1": AlgoSpec(ANTICOR1, {"window": 5}, "Follow-the-loser"),
    "ANTICOR2": AlgoSpec(ANTICOR2, {"window": 5}, "Follow-the-loser"),
    "PAMR": AlgoSpec(PAMR, {"eps": 0.5}, "Follow-the-loser"),
    "CWMR_STD": AlgoSpec(CWMR_STD, {"eps": -0.5}, "Follow-the-loser"),
    "CWMR_VAR": AlgoSpec(CWMR_VAR, {"eps": -0.5}, "Follow-the-loser"),
    "OLMAR": AlgoSpec(OLMAR, {"window": 5, "eps": 10}, "Follow-the-loser"),
    "OLMAR2": AlgoSpec(OLMAR2, {"eps": 10, "alpha": 0.5}, "Follow-the-loser"),
    "RMR": AlgoSpec(RMR, {"eps": 5, "W": 5}, "Follow-the-loser"),
    "WMAMR": AlgoSpec(WMAMR, {"window": 5}, "Follow-the-loser"),
    # risk-based
    "MinVar": AlgoSpec(MinVar, {"window": 30}, "Risk-based"),
    # pattern matching: O(T^2) optimisations, minutes per run
    "BK": AlgoSpec(BK, {"K": 5, "L": 10, "c": 1}, "Pattern-matching", slow=True),
    "CORNK": AlgoSpec(CORNK, {}, "Pattern-matching", slow=True),
    "CORNU": AlgoSpec(CORNU, {}, "Pattern-matching", slow=True),
}

DEFAULT_ALGORITHMS = [name for name, spec in ALGORITHMS.items() if not spec.slow]


class InvalidWeights(ValueError):
    """An algorithm returned something that is not a long-only portfolio."""


@dataclass
class BacktestResult:
    name: str
    portfolio_values: np.ndarray          # (T+1,), starts at 1, net of costs
    weights: np.ndarray                   # (T, N) weights held per period (after tradability rules)
    turnover: np.ndarray                  # (T,) traded fraction of wealth (buys + sells)
    cost_bps: float = 0.0
    delay: int = 0
    n_fallback: int = 0                   # periods where the rule put no weight on a tradable member
    seconds: float = 0.0
    metrics: dict = field(default_factory=dict)


def check_weights(b, n_assets: int) -> np.ndarray:
    """Validate a weight vector; remove round-off, reject anything else."""
    b = np.asarray(b, dtype=float).reshape(-1)
    if b.shape != (n_assets,):
        raise InvalidWeights(f"expected {n_assets} weights, got shape {b.shape}")
    if not np.all(np.isfinite(b)):
        raise InvalidWeights("weights contain NaN or inf")
    if b.min() < -WEIGHT_TOL:
        raise InvalidWeights(f"negative weight {b.min():.3g}")
    if abs(b.sum() - 1.0) > WEIGHT_TOL:
        raise InvalidWeights(f"weights sum to {b.sum():.8f}")
    b = np.clip(b, 0.0, None)
    return b / b.sum()


def apply_tradability(b, drifted, member, traded):
    """Turn a rule's target ``b`` into weights that respect the masks (see
    the module docstring). Returns ``(weights, fell_back)``."""
    frozen = ~traded
    held = np.where(frozen, drifted, 0.0)  # cannot be traded today: keep the drifted weight
    free = 1.0 - held.sum()
    eligible = member & traded
    if not eligible.any():
        if drifted.sum() == 0.0:
            raise ValueError("no tradable index member on the first trading day")
        return drifted.copy(), False      # nothing can be bought: keep the old book
    w = np.where(eligible, b, 0.0)
    if w.sum() > 0.0:
        return held + w / w.sum() * free, False
    # the rule wants only assets that cannot be bought today: do not trade
    # (equal weights on the first day, when there is no book yet)
    if drifted.sum() > 0.0:
        return drifted.copy(), True
    return eligible / eligible.sum(), True


def run_backtest(algorithm, relatives: np.ndarray, window: int = 10, cost_bps: float = 0.0,
                 name: str = "", delay: int = 0, start: int | None = None,
                 members: np.ndarray | None = None, traded: np.ndarray | None = None,
                 warmup: int | None = None) -> BacktestResult:
    """Run one algorithm over a ``(T, N)`` array of price relatives.

    ``algorithm`` is a ``pgportfolio.tdagent.TDAgent``. For period ``t`` it is
    called with the ``window`` relatives ending at ``t-1-delay``, shaped
    ``(1, N, window)``, and the weights it proposed at the previous step. It is
    called once per period, in order, so stateful rules see every relative
    exactly once. Trading covers ``relatives[start:]`` (default
    ``start = window + delay``). Before ``start`` the rule is called on the
    preceding periods without trading (warm-up); ``warmup`` caps how many
    (default: all available). An exception or an invalid weight vector aborts
    the run; it is never replaced by a default portfolio.

    A rule whose class sets ``buy_and_hold = True`` (UBAH) never rebalances:
    after the first trade it keeps the drifted book. (Without this, a delayed
    UBAH would rebalance every day back to holdings that had drifted with
    one-day-stale prices.)
    """
    relatives = np.asarray(relatives, dtype=float)
    n_periods, n_assets = relatives.shape
    if delay < 0:
        raise ValueError("delay must be >= 0")
    first = window + delay
    start = first if start is None else int(start)
    if start < first:
        raise ValueError(f"start={start} leaves fewer than window + delay = {first} periods of history")
    if n_periods <= start:
        raise ValueError(f"need more than {start} periods, got {n_periods}")
    masked = members is not None or traded is not None
    if masked:
        members = np.ones((n_periods, n_assets), bool) if members is None else np.asarray(members, bool)
        traded = np.ones((n_periods, n_assets), bool) if traded is None else np.asarray(traded, bool)
    cost = cost_bps / 1e4

    last_target = np.ones(n_assets) / n_assets
    drifted = np.zeros(n_assets)          # all cash before the first trade
    wealth = 1.0
    portfolio_values = [wealth]
    weights_history, turnover_history = [], []
    n_fallback = 0

    started = time.time()
    # warm-up calls: let stateful rules see relatives[:start - delay] in order
    warm_from = first if warmup is None else max(first, start - int(warmup))
    hold = bool(getattr(algorithm, "buy_and_hold", False))
    for t in range(warm_from, start):
        history = relatives[t - delay - window:t - delay].T[None, :, :]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            last_target = check_weights(algorithm.decide_by_history(history.copy(), last_target.copy()),
                                        n_assets)
    for t in range(start, n_periods):
        history = relatives[t - delay - window:t - delay].T[None, :, :]   # up to t-1-delay
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                     # np.matrix deprecation, 0/0 in Anticor
            b = algorithm.decide_by_history(history.copy(), last_target.copy())
        b = proposal = check_weights(b, n_assets)
        if hold and drifted.sum() > 0.0:
            b = drifted.copy()
        if masked:
            b, fell_back = apply_tradability(b, drifted, members[t], traded[t])
            n_fallback += int(fell_back)

        turnover = float(np.abs(b - drifted).sum())
        gross = float(b @ relatives[t])
        wealth *= (1.0 - cost * turnover) * gross

        drifted = b * relatives[t] / gross
        # the rule gets its own previous proposal back, so its internal
        # accounting is the same for every delay (a delayed run trades exactly
        # the delay-0 weight sequence, ``delay`` periods later)
        last_target = proposal
        portfolio_values.append(wealth)
        weights_history.append(b)
        turnover_history.append(turnover)

    return BacktestResult(
        name=name or type(algorithm).__name__,
        portfolio_values=np.array(portfolio_values),
        weights=np.array(weights_history),
        turnover=np.array(turnover_history),
        cost_bps=cost_bps,
        delay=delay,
        n_fallback=n_fallback,
        seconds=time.time() - started,
    )


def make_algorithm(name: str, relatives: np.ndarray, window: int = 10, start: int | None = None):
    """Instantiate a registered algorithm. Hindsight benchmarks are given the
    price relatives of the trading period ``relatives[start:]`` (default
    ``start = window``)."""
    spec = ALGORITHMS[name]
    params = dict(spec.params)
    if spec.hindsight:
        params["data"] = np.asarray(relatives, dtype=float)[window if start is None else start:]
    return spec.cls(**params)


def run_all(relatives: np.ndarray, algorithms=None, window: int = 10, cost_bps: float = 0.0,
            seed: int = 0, verbose: bool = True, delay: int = 0, start: int | None = None,
            members=None, traded=None, warmup: int | None = None):
    """Run several algorithms on the same data and the same trading dates.

    Returns ``(results, failures)``: a dict of ``BacktestResult`` and a dict
    ``name -> error message`` for algorithms that raised.
    """
    from .metrics import performance_metrics

    names = list(algorithms) if algorithms else list(DEFAULT_ALGORITHMS)
    unknown = [n for n in names if n not in ALGORITHMS]
    if unknown:
        raise KeyError(f"unknown algorithms {unknown}; available: {list(ALGORITHMS)}")
    start = window + delay if start is None else start

    results, failures = {}, {}
    for name in names:
        np.random.seed(seed)   # UP samples its portfolios with the global NumPy RNG
        try:
            algo = make_algorithm(name, relatives, window, start)
            result = run_backtest(algo, relatives, window=window, cost_bps=cost_bps, name=name,
                                  delay=delay, start=start, members=members, traded=traded,
                                  warmup=warmup)
        except Exception as exc:
            failures[name] = f"{type(exc).__name__}: {exc}"
            if verbose:
                print(f"{name:9s} FAILED  {failures[name]}")
            continue
        result.metrics = performance_metrics(result.portfolio_values)
        result.metrics["avg_turnover"] = float(result.turnover.mean())
        results[name] = result
        if verbose:
            m = result.metrics
            print(f"{name:9s} total {m['total_return']:+8.2%}  ann {m['annualized_return']:+8.2%}  "
                  f"Sharpe {m['sharpe_ratio']:+5.2f}  maxDD {m['max_drawdown']:6.2%}  "
                  f"turnover {m['avg_turnover']:6.2%}/day  ({result.seconds:.1f}s)", flush=True)
    return results, failures


def chain_results(parts):
    """Join consecutive runs of one rule (e.g. one per calendar year, each on
    its own universe) into a single wealth curve. Each part starts from cash,
    so the cost of buying the new book is charged; selling the old one at the
    end of a part is not (at most one extra leg of turnover per part)."""
    from .metrics import performance_metrics

    if len(parts) == 1:
        return parts[0]
    pv = [np.array([1.0])]
    for part in parts:
        pv.append(pv[-1][-1] * part.portfolio_values[1:])
    turnover = np.concatenate([p.turnover for p in parts])
    out = BacktestResult(name=parts[0].name, portfolio_values=np.concatenate(pv),
                         weights=np.empty((0, 0)), turnover=turnover, cost_bps=parts[0].cost_bps,
                         delay=parts[0].delay, n_fallback=sum(p.n_fallback for p in parts),
                         seconds=sum(p.seconds for p in parts))
    out.metrics = performance_metrics(out.portfolio_values)
    out.metrics["avg_turnover"] = float(turnover.mean())
    return out
