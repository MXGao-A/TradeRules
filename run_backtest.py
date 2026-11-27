#!/usr/bin/env python
"""Compare online portfolio-selection rules on one equity universe.

Offline, bundled synthetic panel (the default; no edge exists by construction)::

    python run_backtest.py

China A-shares from the Qlib dataset (point-in-time CSI 100 universe,
benchmark CSI 300; run ``python scripts/download_qlib_data.py`` once)::

    python run_backtest.py --dataset csi300 --start 2010-01-01 --end 2020-09-25 \
        --split 2016-01-01 --cost-bps 10

US universes from Yahoo Finance (needs network access; static ticker lists)::

    python run_backtest.py --dataset DOW30

Your own prices (wide CSV: date column, then one column of closes per asset)::

    python run_backtest.py --prices my_prices.csv --name mine

By default the weights held over day t use prices up to the close of t-2 and
are traded at the close of t-1 (``--delay 1``); ``--delay 0`` is the
same-close convention of the OLPS literature.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_ROOT)

from traderules import data as td
from traderules.engine import ALGORITHMS, DEFAULT_ALGORITHMS, chain_results, run_all
from traderules.metrics import performance_metrics
from traderules.report import format_split_table, format_table, save_report, split_table
from traderules.universes import DEFAULT_PERIODS, UNIVERSES

QLIB_MARKETS = ["csi100", "csi300", "csi500"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="synthetic", choices=["synthetic"] + QLIB_MARKETS + list(UNIVERSES),
                   help="'synthetic': bundled simulated panel; csi100/csi300/csi500: Qlib A-share data with "
                        "point-in-time membership; DOW30/NASDAQ100: Yahoo Finance download")
    p.add_argument("--prices", help="path to a CSV of closes; overrides --dataset")
    p.add_argument("--qlib-dir", default=None, help="Qlib cn_data folder (default ~/.qlib/qlib_data/cn_data "
                                                    "or $QLIB_CN_DATA)")
    p.add_argument("--benchmark", default="SH000300", help="Qlib index code used as benchmark (default SH000300)")
    p.add_argument("--universe", default="yearly", choices=["yearly", "start", "daily"],
                   help="Qlib universes. 'yearly' (default): every calendar year is a separate run on the "
                        "index members of the day before its first trade, wealth is chained across years; "
                        "'start': one run on the members of the day before the first trade; 'daily': one "
                        "run on every stock that is a member at some point, non-members can only be sold")
    p.add_argument("--name", help="label used for the output folder and file names")
    p.add_argument("--start", help="first trading date (YYYY-MM-DD); the warm-up data comes from before it")
    p.add_argument("--end", help="last date (YYYY-MM-DD)")
    p.add_argument("--algos", default="default",
                   help="comma-separated names, 'default' (all but the slow pattern-matching rules) or 'all'")
    p.add_argument("--window", type=int, default=10, help="relatives passed to each rule per step (default 10)")
    p.add_argument("--delay", type=int, default=1,
                   help="days between the last price a decision uses and the close it trades at (default 1)")
    p.add_argument("--cost-bps", type=float, default=0.0,
                   help="proportional cost in basis points of traded value, buys and sells (default 0)")
    p.add_argument("--warmup", type=int, default=250,
                   help="periods each rule is fed before its first trade, without trading (default 250; "
                        "with --universe yearly every year starts a fresh rule)")
    p.add_argument("--split", help="first out-of-sample date (YYYY-MM-DD): metrics are reported separately "
                                   "before and after it, and the tradable rule with the best in-sample Sharpe "
                                   "is named as the selected rule")
    p.add_argument("--seed", type=int, default=0, help="seed for the sampling in UP")
    p.add_argument("--refresh", action="store_true", help="ignore the Yahoo price cache")
    p.add_argument("--out", help="output folder (default results/<name>)")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def first_index_on_or_after(dates: pd.DatetimeIndex, day) -> int:
    return int(dates.searchsorted(pd.Timestamp(day))) if day else 0


def load_inputs(args):
    """Return (name, label, source, relatives, members, traded, bench_rel)."""
    warm = args.window + args.delay + 1 + args.warmup
    if args.dataset in QLIB_MARKETS and not args.prices:
        from traderules import qlib_data as qd
        root = args.qlib_dir or qd.DEFAULT_DIR
        calendar = qd.read_calendar(root)
        end = args.end or str(calendar[-1].date())
        i0 = first_index_on_or_after(calendar, args.start)
        load_from = calendar[max(0, i0 - warm)]
        panel = qd.load_panel(str(load_from.date()), end, market=args.dataset,
                              benchmark=args.benchmark, root=root)
        relatives, members, traded, bench = qd.backtest_inputs(panel)
        name = args.name or args.dataset
        label = {"yearly": f"{args.dataset.upper()} members at the start of each year",
                 "start": f"{args.dataset.upper()} members at the first trade",
                 "daily": f"{args.dataset.upper()} daily point-in-time members"}[args.universe]
        return name, label, f"qlib:{args.dataset}", relatives, members, traded, bench

    if args.prices:
        name = args.name or os.path.splitext(os.path.basename(args.prices))[0]
        label, source = name, f"csv:{os.path.basename(args.prices)}"
        prices = td.load_price_csv(args.prices)
    elif args.dataset == "synthetic":
        name = args.name or "synthetic"
        label, source = "SYNTHETIC panel (simulated, not market data)", "synthetic:data/synthetic_panel.csv"
        prices = td.load_price_csv(td.SYNTHETIC_PANEL)
    else:
        name = args.name or args.dataset
        label, source = args.dataset, "yahoo"
        start, end = DEFAULT_PERIODS[args.dataset]
        args.start, args.end = args.start or start, args.end or end
        # download a few extra months so the warm-up comes from before --start
        dl_start = str((pd.Timestamp(args.start) - pd.Timedelta(days=60)).date())
        prices = td.get_yahoo_panel(args.dataset, UNIVERSES[args.dataset], dl_start, args.end,
                                    refresh=args.refresh)
    prices = td.clean_prices(prices)
    if args.end:
        prices = prices.loc[:args.end]
    i0 = first_index_on_or_after(prices.index, args.start)
    prices = prices.iloc[max(0, i0 - warm):]
    return name, label, source, td.price_relatives(prices), None, None, None


def main(argv=None):
    args = parse_args(argv)
    name, label, source, relatives, members, traded, bench = load_inputs(args)

    if args.algos == "default":
        algos = DEFAULT_ALGORITHMS
    elif args.algos == "all":
        algos = list(ALGORITHMS)
    else:
        algos = [a.strip() for a in args.algos.split(",") if a.strip()]

    first = args.window + args.delay
    start = max(first, first_index_on_or_after(relatives.index, args.start))
    if start >= len(relatives):
        print("Not enough data after --start.")
        return 1
    segments = [(start, len(relatives))]
    if members is not None and args.universe == "yearly":
        years = relatives.index[start:].year
        cuts = [start + int(i) for i in np.flatnonzero(np.diff(years)) + 1]
        bounds = [start] + cuts + [len(relatives)]
        segments = list(zip(bounds[:-1], bounds[1:]))

    # wealth is 1 at the close before the first traded period
    curve_dates = relatives.index[start - 1:]
    meta = {
        "label": label,
        "source": source,
        "start": str(relatives.index[start].date()),
        "end": str(relatives.index[-1].date()),
        "n_assets": int(relatives.shape[1]),
        "n_trading_periods": int(len(relatives) - start),
        "window": args.window,
        "delay": args.delay,
        "cost_bps": args.cost_bps,
        "seed": args.seed,
        "warmup": args.warmup,
    }
    if members is not None:
        meta["universe"] = args.universe
        meta["benchmark"] = args.benchmark
        meta["segments"] = []
    print(f"{label}: {meta['n_trading_periods']} trading days ({meta['start']} to {meta['end']}), "
          f"delay {args.delay}, cost {args.cost_bps:g} bps\n")

    seg_results, failures = [], {}
    for seg_start, seg_end in segments:
        rel, mem, trd = relatives.iloc[:seg_end], members, traded
        if members is not None:
            mem, trd = members.iloc[:seg_end], traded.iloc[:seg_end]
            if args.universe in ("start", "yearly"):
                # members[t] is the membership on the day the period-t book is
                # set up, so row seg_start is what is known at the first trade
                keep = mem.columns[mem.iloc[seg_start].values]
                rel, trd = rel[keep], trd[keep]
                mem = pd.DataFrame(True, index=mem.index, columns=keep)
            meta["segments"].append({"start": str(rel.index[seg_start].date()),
                                     "end": str(rel.index[-1].date()),
                                     "n_assets": int(rel.shape[1]),
                                     "avg_members": float(mem.iloc[seg_start:].sum(axis=1).mean())})
            if len(segments) > 1:
                print(f"-- {rel.index[seg_start].date()} to {rel.index[-1].date()}: {rel.shape[1]} assets")
        res, fail = run_all(
            rel.values, algos, window=args.window, cost_bps=args.cost_bps, seed=args.seed,
            verbose=not args.quiet, delay=args.delay, start=seg_start, warmup=args.warmup,
            members=None if mem is None else mem.values, traded=None if trd is None else trd.values)
        seg_results.append(res)
        failures.update(fail)
    names = [n for n in algos if n not in failures and all(n in r for r in seg_results)]
    results = {n: chain_results([r[n] for r in seg_results]) for n in names}
    if members is None:
        meta["n_assets"] = int(relatives.shape[1])
        meta["assets"] = list(relatives.columns)
    if not results:
        print("No algorithm completed.")
        return 1

    benchmark = None
    if bench is not None:
        pv = np.concatenate([[1.0], np.cumprod(bench.values[start:])])
        benchmark = (args.benchmark, pv, performance_metrics(pv))

    split = None
    if args.split:
        k = int(curve_dates.searchsorted(pd.Timestamp(args.split))) - 1
        if not 1 <= k < len(curve_dates) - 2:
            print(f"--split {args.split} is not inside the backtest period")
            return 1
        split = split_table(results, k, benchmark)
        meta["split"] = {"in_sample": [meta["start"], str(curve_dates[k].date())],
                         "out_of_sample": [str(curve_dates[k + 1].date()), meta["end"]],
                         "selected_by_in_sample_sharpe": split.attrs["selected"]}

    out_dir = args.out or os.path.join(REPO_ROOT, "results", name)
    table = save_report(results, failures, out_dir, name, meta, dates=curve_dates, benchmark=benchmark,
                        split=split)
    print("\n" + format_table(table))
    if split is not None:
        ins, oos = meta["split"]["in_sample"], meta["split"]["out_of_sample"]
        print(f"\nIn-sample {ins[0]} to {ins[1]}  |  out-of-sample {oos[0]} to {oos[1]}")
        print(format_split_table(split))
        print(f"Selected by in-sample Sharpe (tradable rules only): {split.attrs['selected']}")
    if failures:
        print("\nFailed: " + "; ".join(f"{k} ({v})" for k, v in failures.items()))
    print(f"\nWrote table, JSON, wealth curves and plots to {os.path.relpath(out_dir)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
