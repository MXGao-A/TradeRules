"""Tables, JSON and plots for a set of backtest results."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .engine import ALGORITHMS

# categorical slots, used in this fixed order inside each panel
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK_2, GRID, AXIS, REFERENCE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"

# equity-curve panels: (title, algorithms)
PANELS = [
    ("Benchmarks", ["UBAH", "CRP", "BEST", "BCRP"]),
    ("Follow-the-winner", ["UP", "EG", "ONS", "SP", "M0"]),
    ("Follow-the-loser: Anticor, PAMR, CWMR", ["ANTICOR1", "ANTICOR2", "PAMR", "CWMR_STD", "CWMR_VAR"]),
    ("Follow-the-loser: moving-average reversion", ["OLMAR", "OLMAR2", "RMR", "WMAMR"]),
    ("Risk-based and pattern-matching", ["MinVar", "BK", "CORNK", "CORNU"]),
]

METRIC_COLUMNS = [
    ("total_return", "Total Return"),
    ("annualized_return", "Annualized Return"),
    ("annualized_volatility", "Annualized Volatility"),
    ("sharpe_ratio", "Sharpe Ratio"),
    ("max_drawdown", "Max Drawdown"),
    ("calmar_ratio", "Calmar Ratio"),
    ("avg_turnover", "Avg Daily Turnover"),
]


def summary_table(results: dict, benchmark=None) -> pd.DataFrame:
    """One row per algorithm, numeric columns, sorted by total return (descending).

    ``benchmark`` is an optional ``(name, portfolio_values, metrics)`` tuple for
    a buy-and-hold index; it gets its own row (family "Index", turnover 0).
    """
    rows = []
    if benchmark is not None:
        b_name, _, b_metrics = benchmark
        row = {"Algorithm": f"{b_name} (index)", "Family": "Index", "Hindsight": False}
        for key, label in METRIC_COLUMNS:
            row[label] = b_metrics.get(key, 0.0)
        rows.append(row)
    for name, res in results.items():
        spec = ALGORITHMS.get(name)
        row = {"Algorithm": name,
               "Family": spec.family if spec else "",
               "Hindsight": bool(spec.hindsight) if spec else False}
        for key, label in METRIC_COLUMNS:
            row[label] = res.metrics[key]
        rows.append(row)
    table = pd.DataFrame(rows)
    return table.sort_values("Total Return", ascending=False, kind="stable").reset_index(drop=True)


def format_table(table: pd.DataFrame) -> str:
    """Plain-text rendering with percentages."""
    out = table.copy()
    for col in ["Total Return", "Annualized Return", "Annualized Volatility", "Max Drawdown",
                "Avg Daily Turnover"]:
        out[col] = out[col].map(lambda v: f"{v:.2%}")
    for col in ["Sharpe Ratio", "Calmar Ratio"]:
        out[col] = out[col].map(lambda v: f"{v:.2f}")
    out["Hindsight"] = out["Hindsight"].map(lambda v: "yes" if v else "")
    return out.to_string(index=False)


def _style_axes(ax):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_portfolio_values(results: dict, path: str, title: str, dates=None, benchmark=None) -> None:
    """Wealth curves as small multiples by algorithm family, shared log scale.

    Equal-weight CRP is drawn in grey in every panel as the common reference,
    and the benchmark index (if given) as a thin dark line.
    """
    panels = [(t, [n for n in names if n in results]) for t, names in PANELS]
    panels = [(t, names) for t, names in panels if names]
    known = {n for _, names in PANELS for n in names}
    other = [n for n in results if n not in known]
    for i in range(0, len(other), len(SERIES_COLORS)):
        panels.append(("Other", other[i:i + len(SERIES_COLORS)]))

    n_cols = 2 if len(panels) > 1 else 1
    n_rows = int(np.ceil(len(panels) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7.0 * n_cols, 3.6 * n_rows),
                             sharex=True, sharey=True, squeeze=False)
    fig.patch.set_facecolor("white")
    n_points = len(next(iter(results.values())).portfolio_values)
    x = dates if dates is not None and len(dates) == n_points else np.arange(n_points)

    for ax, (panel_title, names) in zip(axes.ravel(), panels):
        _style_axes(ax)
        if "CRP" in results and "CRP" not in names:
            ax.plot(x, results["CRP"].portfolio_values, color=REFERENCE, linewidth=1.2,
                    linestyle=(0, (4, 2)), label="CRP (reference)", zorder=2)
        if benchmark is not None:
            ax.plot(x, benchmark[1], color=INK, linewidth=0.9, label=f"{benchmark[0]}  {benchmark[1][-1]:.2f}",
                    zorder=2)
        for color, name in zip(SERIES_COLORS, names):
            pv = results[name].portfolio_values
            ax.plot(x, pv, color=color, linewidth=1.6, label=f"{name}  {pv[-1]:.2f}", zorder=3)
        ax.axhline(1.0, color=AXIS, linewidth=1.0, zorder=1)
        ax.set_yscale("log")
        ax.set_title(panel_title, loc="left", fontsize=11, color=INK)
        legend = ax.legend(loc="upper left", fontsize=8.5, frameon=False, ncol=2,
                           title="final wealth", title_fontsize=8.5, alignment="left")
        for text in legend.get_texts():
            text.set_color(INK_2)
        legend.get_title().set_color(INK_2)
    for idx in range(len(panels), n_rows * n_cols):
        row, col = divmod(idx, n_cols)
        axes[row, col].set_visible(False)
        if row > 0:                                   # the panel above is now the bottom one
            axes[row - 1, col].tick_params(labelbottom=True)

    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    all_pv = np.concatenate([r.portfolio_values for r in results.values()]
                            + ([benchmark[1]] if benchmark is not None else []))
    lo, hi = all_pv.min(), all_pv.max()
    ticks = [t for t in (0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 7, 10, 20, 50, 100)
             if lo * 0.9 <= t <= hi * 1.6]
    for ax in axes.ravel()[:len(panels)]:
        ax.set_ylim(lo * 0.9, hi * 1.6)
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    for ax in axes[:, 0]:
        ax.set_ylabel("Wealth (start = 1, log scale)", fontsize=9, color=INK_2)
    if dates is None or len(dates) != n_points:
        for ax in axes[-1, :]:
            ax.set_xlabel("Trading days", fontsize=9, color=INK_2)
    else:
        import matplotlib.dates as mdates
        for ax in axes.ravel():
            ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=8))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


def plot_performance_metrics(results: dict, path: str, title: str) -> None:
    """Horizontal bars per metric, algorithms in registry (family) order."""
    order = [n for n in ALGORITHMS if n in results] + [n for n in results if n not in ALGORITHMS]
    metrics = [
        ("annualized_return", "Annualised return", True),
        ("sharpe_ratio", "Sharpe ratio (rf = 0)", False),
        ("max_drawdown", "Maximum drawdown", True),
        ("avg_turnover", "Average daily turnover (one-way)", True),
    ]
    fig, axes = plt.subplots(1, len(metrics), figsize=(15, 0.33 * len(order) + 1.8), sharey=True)
    fig.patch.set_facecolor("white")
    y = np.arange(len(order))
    hindsight = [bool(ALGORITHMS[n].hindsight) if n in ALGORITHMS else False for n in order]
    colors = [REFERENCE if h else SERIES_COLORS[0] for h in hindsight]

    from matplotlib.ticker import FuncFormatter
    for ax, (key, label, as_percent) in zip(axes, metrics):
        _style_axes(ax)
        ax.grid(False, axis="y")
        values = [results[n].metrics[key] for n in order]
        ax.barh(y, values, height=0.62, color=colors, zorder=3)
        ax.axvline(0.0, color=AXIS, linewidth=1.0, zorder=2)
        ax.set_title(label, loc="left", fontsize=10.5, color=INK)
        if as_percent:
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(order, fontsize=9, color=INK)
    axes[0].invert_yaxis()
    if any(hindsight):
        fig.text(0.01, 0.01, "Grey: hindsight benchmarks (weights chosen with knowledge of the whole period).",
                 fontsize=8.5, color=INK_2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


def save_report(results: dict, failures: dict, out_dir: str, name: str, meta: dict, dates=None,
                benchmark=None):
    """Write the table (CSV), metrics and run metadata (JSON), wealth curves (CSV) and plots."""
    os.makedirs(out_dir, exist_ok=True)
    table = summary_table(results, benchmark)
    table.to_csv(os.path.join(out_dir, f"algorithm_performance_{name}.csv"), index=False,
                 float_format="%.6f")

    detailed = {
        "run": meta,
        "failed": failures,
        "metrics": {n: {k: float(v) for k, v in r.metrics.items()} for n, r in results.items()},
        "fallback_periods": {n: int(r.n_fallback) for n, r in results.items()},
    }
    if benchmark is not None:
        detailed["benchmark"] = {"name": benchmark[0], "metrics": {k: float(v) for k, v in benchmark[2].items()}}
    with open(os.path.join(out_dir, f"detailed_results_{name}.json"), "w") as f:
        json.dump(detailed, f, indent=2)

    n_points = len(next(iter(results.values())).portfolio_values)
    index = dates if dates is not None and len(dates) == n_points else np.arange(n_points)
    curves = pd.DataFrame({n: r.portfolio_values for n, r in results.items()}, index=index)
    if benchmark is not None:
        curves[benchmark[0]] = benchmark[1]
    curves.to_csv(os.path.join(out_dir, f"portfolio_values_{name}.csv"),
                  index_label="date" if dates is not None else "period", float_format="%.6f")

    period = f"{meta.get('start', '')} to {meta.get('end', '')}"
    cost = meta.get("cost_bps", 0)
    subtitle = (f"{meta.get('label', name)}, {period}, {meta.get('n_assets')} assets, "
                f"delay {meta.get('delay', 0)}, cost {cost:g} bps")
    plot_portfolio_values(results, os.path.join(out_dir, f"portfolio_values_{name}.png"),
                          f"Wealth curves: {subtitle}", dates=dates, benchmark=benchmark)
    plot_performance_metrics(results, os.path.join(out_dir, f"performance_metrics_{name}.png"),
                             f"Performance metrics: {subtitle}")
    return table
