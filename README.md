<div align="center">

# TradeRules

**Twenty online portfolio-selection rules (OLMAR, PAMR, CWMR, Anticor, ONS, UP, ...) backtested on China A-shares with point-in-time index membership, delayed execution and transaction costs**

[![tests](https://github.com/MXGao-A/TradeRules/actions/workflows/tests.yml/badge.svg)](https://github.com/MXGao-A/TradeRules/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![stack](https://img.shields.io/badge/stack-NumPy%20%C2%B7%20SciPy%20%C2%B7%20pandas%20%C2%B7%20cvxopt-4B8BBE)
![data](https://img.shields.io/badge/data-Qlib%20CN%20daily-8a5cf6)

<img src="results/csi100/portfolio_values_csi100.png" alt="Wealth curves of all rules on the point-in-time CSI 100 universe, 2010-2020, 10 bps costs" width="100%">

</div>

Rule-based portfolio selection asks a simple question: given yesterday's price relatives, how should wealth be spread across N stocks today? The online portfolio-selection (OLPS) literature offers rules that follow the winners (EG, ONS, UP), follow the losers (OLMAR, PAMR, CWMR, RMR, Anticor), or match patterns (BK, CORN). Papers usually report them with same-close execution and no costs. This repository runs them under conditions an investor would actually face: a point-in-time CSI 100 universe, decisions executed one day after the last price they use, 10 bps per side in transaction costs, suspended stocks frozen, and an in-sample / out-of-sample split. The CSI 300 index is the benchmark.

The rule implementations come from the `tdagent` module of [PGPortfolio](https://github.com/ZhengyaoJiang/PGPortfolio) (GPL-3.0; it was itself ported from Marigold's [universal-portfolios](https://github.com/Marigold/universal-portfolios)). A correctness review fixed many bugs in them; see [Bugs fixed](#bugs-fixed).

## At a glance

| | |
|---|---|
| **Data** | Public Qlib China A-share daily dataset (adjusted closes and volumes, 2010-01 to 2020-09), read straight from its binary files, no `qlib` package |
| **Universe** | CSI 100 members on the day before each year's first trade (point-in-time from Qlib's `instruments/csi100.txt`); 211 different stocks over the period, about 100 at a time |
| **Execution** | Weights for day *t* use closes up to *t-2* and trade at the close of *t-1* (`--delay 1`); stocks that did not trade that day (suspended, not yet listed) cannot be bought or sold |
| **Costs** | 10 bps of traded value, on buys and sells, charged on turnover against the drifted book |
| **Split** | In-sample 2010-01-04 to 2015-12-31, out-of-sample 2016-01-04 to 2020-09-25; rule parameters are the literature defaults, fixed before the run |
| **Headline** | No tradable rule beats the CSI 300 out of sample after costs. Passive rules (UBAH, CRP, EG, UP) track the index; all eight follow-the-loser rules lose 25-55% a year out of sample |

> [!NOTE]
> Every number below was produced in this repository by the commands shown, and the outputs are committed under [`results/`](results/). They are backtests on historical data, not live performance.

## Quick start

```bash
git clone https://github.com/MXGao-A/TradeRules.git && cd TradeRules
pip install -r requirements.txt

python -m pytest -q                         # 70 tests, about 25 s, no data needed
python run_backtest.py --cost-bps 10        # all rules on the bundled SYNTHETIC panel, a few seconds
```

The bundled panel ([`data/synthetic_panel.csv`](data/synthetic_panel.csv), 30 simulated stocks, 757 days) has returns that are independent over time, so no rule has an edge on it by construction. It only shows that the pipeline runs. For real data:

```bash
python scripts/download_qlib_data.py        # ~200 MB into ~/.qlib/qlib_data/cn_data (once)

python run_backtest.py --dataset csi100 --start 2010-01-01 --end 2020-09-25 \
    --split 2016-01-01 --cost-bps 10        # about 4 minutes on 2 CPUs, < 0.5 GB RAM
```

Useful flags: `--algos OLMAR,PAMR,CRP` (or `all`, which adds the slow pattern-matching rules BK, CORN-K and CORN-U), `--delay 0` (same-close convention of the papers), `--universe start|daily|yearly`, `--dataset csi300|csi500`, `--prices my.csv` for your own panel of closes, and `--dataset DOW30|NASDAQ100` for Yahoo Finance (needs network and `pip install yfinance`; those ticker lists are static and carry survivorship bias).

## Results: CSI 100, 2010-2020

Command: the `csi100` run above. Outputs: [`results/csi100/`](results/csi100/). All figures are net of 10 bps costs; the risk-free rate is 0; there are 252 trading days per year.

| Rule | Family | IS ann. return | IS Sharpe | OOS ann. return | OOS Sharpe | OOS max DD | Turnover / day |
|---|---|---:|---:|---:|---:|---:|---:|
| SH000300 (index) | Benchmark | 0.75% | 0.16 | 4.60% | 0.33 | 32.5% | 0% |
| UBAH | Benchmark | 1.30% | 0.18 | 6.27% | 0.40 | 30.9% | 0.4% |
| CRP (equal weight, daily rebalance) | Benchmark | 1.80% | 0.20 | 3.70% | 0.28 | 29.9% | 1.5% |
| UP | Follow-the-winner | 1.77% | 0.20 | 3.69% | 0.28 | 30.0% | 1.5% |
| EG | Follow-the-winner | 1.74% | 0.20 | 3.78% | 0.29 | 30.0% | 1.5% |
| SP | Follow-the-winner | 1.53% | 0.19 | 3.59% | 0.28 | 29.9% | 1.8% |
| M0 | Follow-the-winner | -0.23% | 0.13 | 2.79% | 0.24 | 34.2% | 1.9% |
| **ONS** (best IS Sharpe, so the selected rule) | Follow-the-winner | 2.49% | 0.23 | **-17.37%** | -0.51 | 68.4% | 5.6% |
| MinVar (shrunk covariance) | Risk-based | -3.67% | -0.07 | -9.12% | -0.69 | 42.7% | 25.9% |
| ANTICOR1 | Follow-the-loser | -13.02% | -0.31 | -24.91% | -0.88 | 79.5% | 82.7% |
| ANTICOR2 | Follow-the-loser | -20.04% | -0.54 | -29.11% | -0.85 | 86.3% | 95.0% |
| WMAMR | Follow-the-loser | -26.06% | -0.55 | -34.63% | -0.60 | 94.3% | 64.5% |
| RMR | Follow-the-loser | -26.20% | -0.45 | -44.75% | -1.11 | 94.6% | 102.5% |
| OLMAR | Follow-the-loser | -28.43% | -0.52 | -45.55% | -1.11 | 94.8% | 103.5% |
| CWMR_STD | Follow-the-loser | -30.74% | -0.85 | -49.09% | -1.76 | 95.9% | 113.6% |
| CWMR_VAR | Follow-the-loser | -30.76% | -0.85 | -49.12% | -1.76 | 95.9% | 113.6% |
| OLMAR2 | Follow-the-loser | -37.42% | -0.78 | -52.87% | -1.46 | 97.0% | 125.6% |
| PAMR | Follow-the-loser | -39.27% | -1.14 | -54.73% | -1.92 | 97.6% | 137.8% |
| *BEST (hindsight)* | *Benchmark* | *105.2%* | *1.71* | *114.1%* | *2.09* | *29.3%* | *0.4%* |
| *BCRP (hindsight)* | *Benchmark* | *107.6%* | *1.90* | *113.6%* | *2.22* | *22.2%* | *0.8%* |

IS = in-sample (2010-01-04 to 2015-12-31), OOS = out-of-sample (2016-01-04 to 2020-09-25). Turnover is the OOS average. BEST and BCRP choose their weights knowing each year's prices in advance. They are upper bounds, not strategies.

**What the numbers say**

- **Choosing a rule in-sample does not work.** ONS had the best in-sample Sharpe (0.23, barely above CRP's 0.20). Out of sample it lost 17% a year while the index gained 4.6%.
- **Costs alone do not explain the losses.** Follow-the-loser rules put most of their wealth into one or two of yesterday's losers and rebuild the book every day (65-140% turnover a day), so 10 bps costs them 14-23 percentage points of annualised return. Even without costs ([`results/csi100_gross/`](results/csi100_gross/), same command with `--cost-bps 0`), OLMAR, OLMAR2, PAMR, RMR, CWMR and WMAMR lose 14-24% a year over 2010-2020. Gross, ANTICOR1 has the best in-sample Sharpe of all tradable rules (0.42), so in-sample selection would pick it, and it loses 7.5% a year out of sample.
- **The papers' convention would not help here either.** With same-close execution and no costs (`--delay 0 --cost-bps 0`, [`results/csi100_delay0_gross/`](results/csi100_delay0_gross/)), OLMAR loses 43% a year and PAMR 59%. The reason is in the data. Among CSI 100 stocks, yesterday's bottom quintile underperforms yesterday's top quintile by 12.6 bps the next day (short-term continuation, not reversal). Only at a two-day lag does the sign flip (+4.9 bps). Mean-reversion rules bet on reversal at lag one.
- **The passive rules are the index in disguise.** UP with 10,000 sampled portfolios, EG with η = 0.05 and SP all end within 0.2 percentage points a year of equal-weight CRP over 2010-2020.

## How it works

```math
x_t = \frac{p_t}{p_{t-1}}, \qquad
W_t = W_{t-1}\left(1 - c\,\lVert b_t - \tilde b_{t-1}\rVert_1\right)\, b_t^\top x_t, \qquad
\tilde b_{t} = \frac{b_t \odot x_t}{b_t^\top x_t}
```

`b_t` is the book held over period *t*. It is chosen from `x_1 ... x_{t-1-d}` with delay *d* = 1. `\tilde b` is the book after the price move, and *c* = 10 bps. Each rule is a `TDAgent` with a single method, `decide_by_history(x, last_b)`, called once per period in order. The engine ([`traderules/engine.py`](traderules/engine.py)):

- validates every weight vector and treats an exception or an invalid portfolio as an error, never as "use equal weights";
- applies tradability: a stock that did not trade on the trade day keeps its drifted weight, and the rule's weights on the rest are rescaled to fill what is left;
- re-forms the universe every January from the members on the day before the first trade, starts a fresh rule fed 250 days of warm-up history, and chains the wealth curves (each year's opening purchase is charged).

The data reader ([`traderules/qlib_data.py`](traderules/qlib_data.py)) reads Qlib's `features/<code>/<field>.day.bin` files: little-endian float32, with the first element giving the calendar offset. It builds point-in-time membership from `instruments/<index>.txt`. Moves larger than ±22% between two bars at most 5 days apart cannot happen under A-share price limits. In this dataset they are stale adjustment factors or bad prints (e.g. SH603259 and SZ002714 on 2020-06-01), so their relative is set to 1 and the day is marked untradable.

## Bugs fixed

The original code (`yahoo_finance_backtest.py` plus the vendored `pgportfolio/tdagent`, on `main` before this rewrite) ran, but several of its results were artefacts. Each fix below that is testable has a test in [`tests/`](tests/).

**Backtest loop and metrics**

1. **Silent fallback to equal weights.** Any exception inside a rule was caught, and that day's weights were replaced by 1/N. Every rule that crashed therefore looked like CRP. In the committed author results ([`results/author_run_2025-04/`](results/author_run_2025-04/)), BEST, SP, CWMR_VAR and (NASDAQ 100) ONS have exactly CRP's numbers. Errors now abort the run and are reported.
2. **Rules that never ran.** The rules were built with wrong keyword arguments: `OLMAR2(window=)`, `RMR(window=)`, `BK(w=)`. UBAH hard-coded 12 assets. All four raised on construction and were missing from every result table.
3. **Wrong maximum drawdown**: the largest *absolute* drop was divided by the *global* peak instead of measuring each drop from its own running peak. For example, 1.2 → 0.9 → 1.5 → 1.2 gave 20% instead of 25%.
4. **Results table sorted as text**: percentages were sorted as strings, so "9.84%" ranked above "13.89%".
5. **No transaction costs and no execution delay.** Costs are now charged on turnover against the drifted book. The default execution lag is one day.
6. **Back-filled prices and survivorship bias.** Missing prices were back-filled with later prices, and the universes were 2025 ticker lists applied to 2022-2024. The A-share universes are now point-in-time.
7. **Code that no longer runs**: `fillna(method=...)` was removed in pandas 3, and `np.mat` (used by ONS) in NumPy 2.

**Rules**

8. **CWMR**: `m = len(x)` was 1 after a reshape, so the covariance was normalised by 1 instead of m². A negative discriminant gave NaN weights, and CWMR_VAR had no `update` method at all (so it fell back to CRP every day).
9. **SP** never used the price relatives: it stayed at 1/N forever. It now drifts the book with prices before mixing with uniform.
10. **M0** predicted from counts that left out the latest period (one-period-stale signal).
11. **RMR** took the L1-median over the last W closes *excluding* the latest one.
12. **Anticor** credited each expert with the return of weights fitted to that same day's relative, and combined the experts using wealth one period out of date. Assets also claimed transfers from themselves (`>=` instead of the paper's strict `>`). ANTICOR1 did not let expert holdings drift with prices, although ANTICOR2 did.
13. **BK** experts overwrote each other and the whole-history expert (row index `(k-1)*L+l` with `k` from 0). **CORN-K** combined one expert too few and raised `IndexError` when only one expert was kept. **CORN-U** credited expert *k* with expert *k-1*'s return.
14. **BEST / BCRP** loaded their hindsight data from modules that do not exist in this repository. They now take the evaluation-period data explicitly and are labelled as hindsight benchmarks. The BCRP objective `prod(X b)` underflowed over long periods and was replaced by the mean log return.
15. **UBAH with delay** (introduced and caught during this rewrite): a delayed UBAH rebalanced every day back to weights drifted on one-day-stale prices. It now never trades after the first day.

**Changed on purpose (not bugs):** MinVar now uses a Ledoit-Wolf shrunk covariance, because with 30 days and 100 stocks the sample covariance is singular and the original optimiser jumped between corners of the simplex every day. Pattern matching (BK, CORN) uses a vectorised window search with the same definition.

## Repository layout

```
run_backtest.py              CLI: data -> rules -> tables, JSON, wealth curves, plots
traderules/
  engine.py                  backtest loop, costs, delay, tradability, algorithm registry
  qlib_data.py               direct reader for the Qlib CN dataset, point-in-time membership, download
  metrics.py                 returns, Sharpe, drawdown, Calmar (252-day annualisation)
  report.py                  summary and in-/out-of-sample tables, figures
  data.py, universes.py      CSV / Yahoo loaders, synthetic generator, static US ticker lists
pgportfolio/tdagent/         the rules (from PGPortfolio, GPL-3.0; see pgportfolio/LICENSE)
scripts/                     download_qlib_data.py, make_synthetic_panel.py
tests/                       70 pytest tests: hand-computed costs, no-look-ahead, planted signal, reader
results/csi100*/             the real-data runs quoted above
results/synthetic/           output of the offline demo
results/author_run_2025-04/  the original author's Yahoo runs, made with the buggy code (kept for reference)
```

## Status / limitations

- The main run uses CSI 100, not CSI 300, because ONS, MinVar and CWMR are 10-16× slower at 300 stocks. From a one-year timing, a full CSI 300 run should take about 25 minutes on 2 CPUs (`--dataset csi300`); it was not run.
- Execution is at the close, with a flat 10 bps cost. Limit-up/limit-down days, the bid-ask spread, market impact and the A-share T+1 rule are not modelled. A stock that is delisted mid-year stays frozen at its last price until the yearly rebuild.
- Rule parameters are the literature defaults. No parameter search was done, so the out-of-sample period has not been touched by tuning. The flip side is that no rule was given a chance to adapt to A-shares.
- CWMR_STD and CWMR_VAR give nearly identical results. With the recommended threshold ε = -0.5 (log form) the constraint is so tight that both go all-in on the latest loser almost every day.
- The pattern-matching rules (BK, CORN-K, CORN-U) are tested on small synthetic panels only. They are O(T²) per run and were not run on the real data.
- The Yahoo Finance path and the author's 2025 results could not be re-run here (no network).
- Licence: `pgportfolio/` is GPL-3.0 (PGPortfolio). The top-level `LICENSE` file (MIT) predates this review; distributing the combined work is subject to the GPL.

## References

- B. Li and S. C. H. Hoi, *Online portfolio selection: a survey*, ACM Computing Surveys 46(3), 2014.
- B. Li and S. C. H. Hoi, *On-line portfolio selection with moving average reversion* (OLMAR), ICML 2012.
- B. Li, P. Zhao, S. C. H. Hoi, V. Gopalkrishnan, *PAMR: passive aggressive mean reversion*, Machine Learning 87, 2012.
- B. Li, S. C. H. Hoi, P. Zhao, V. Gopalkrishnan, *Confidence weighted mean reversion* (CWMR), ACM TKDD 7(1), 2013.
- A. Borodin, R. El-Yaniv, V. Gogan, *Can we learn to beat the best stock* (Anticor), JAIR 21, 2004.
- A. Agarwal, E. Hazan, S. Kale, R. Schapire, *Algorithms for portfolio management based on the Newton method* (ONS), ICML 2006.
- T. Cover, *Universal portfolios*, Mathematical Finance 1(1), 1991.
- L. Györfi, G. Lugosi, F. Udina, *Nonparametric kernel-based sequential investment strategies* (BK), Mathematical Finance 16, 2006.
- O. Ledoit and M. Wolf, *A well-conditioned estimator for large-dimensional covariance matrices*, JMVA 88, 2004.
- Z. Jiang, D. Xu, J. Liang, [PGPortfolio](https://github.com/ZhengyaoJiang/PGPortfolio) (source of `pgportfolio/tdagent`); Marigold, [universal-portfolios](https://github.com/Marigold/universal-portfolios).
- Data: Microsoft [Qlib](https://github.com/microsoft/qlib) China A-share daily dataset, mirror at [SunsetWolf/qlib_dataset](https://github.com/SunsetWolf/qlib_dataset).
