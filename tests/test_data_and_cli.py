import json
import os

import numpy as np
import pandas as pd
import pytest

import run_backtest
from traderules import data as td
from traderules.report import summary_table
from traderules.engine import run_all
from traderules.universes import UNIVERSES


def test_price_relatives():
    prices = pd.DataFrame({"A": [10.0, 11.0, 9.9], "B": [5.0, 5.0, 10.0]},
                          index=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]))
    rel = td.price_relatives(prices)
    assert rel.shape == (2, 2)
    assert np.allclose(rel.values, [[1.1, 1.0], [0.9, 2.0]])


def test_clean_prices_forward_fills_and_never_back_fills():
    idx = pd.bdate_range("2024-01-01", periods=40)
    prices = pd.DataFrame({"A": np.linspace(10, 20, 40), "B": np.linspace(5, 6, 40),
                           "LATE": np.linspace(1, 2, 40)}, index=idx)
    prices.loc[idx[10], "A"] = np.nan          # a gap
    prices.loc[idx[0], "B"] = np.nan           # a missing first price
    prices.loc[idx[:20], "LATE"] = np.nan      # listed half-way through
    clean = td.clean_prices(prices)
    assert list(clean.columns) == ["A", "B"]                   # thinly covered asset dropped
    assert clean.index[0] == idx[1]                            # starts when every asset has a price
    assert clean.loc[idx[10], "A"] == clean.loc[idx[9], "A"]   # gap filled with the previous close
    assert not clean.isna().any().any()


def test_synthetic_generator():
    a = td.make_synthetic_prices(n_assets=6, n_days=50, seed=1)
    b = td.make_synthetic_prices(n_assets=6, n_days=50, seed=1)
    assert a.equals(b)
    assert a.shape == (51, 6) and (a.values > 0).all()
    assert list(a.columns)[:2] == ["SYN01", "SYN02"]
    assert not a.equals(td.make_synthetic_prices(n_assets=6, n_days=50, seed=2))


def test_bundled_panel_is_the_synthetic_one():
    prices = td.load_price_csv(td.SYNTHETIC_PANEL)
    assert prices.shape == (757, 30)
    assert all(c.startswith("SYN") for c in prices.columns)
    assert (prices.iloc[0] == 100.0).all()


def test_universes():
    assert len(UNIVERSES["DOW30"]) == 29
    assert set(UNIVERSES) == {"DOW30", "NASDAQ100"}     # A-share universes come from the Qlib data
    for tickers in UNIVERSES.values():
        assert len(tickers) == len(set(tickers))


def test_summary_table_sorts_numerically():
    rel = td.price_relatives(td.make_synthetic_prices(n_assets=5, n_days=60, seed=4)).values
    results, _ = run_all(rel, ["CRP", "UBAH", "PAMR", "OLMAR", "BEST"], verbose=False)
    table = summary_table(results)
    assert table["Total Return"].is_monotonic_decreasing
    assert table["Total Return"].dtype == float


def test_cli_offline_run(tmp_path):
    code = run_backtest.main(["--algos", "CRP,UBAH,OLMAR,BCRP", "--cost-bps", "5", "--out", str(tmp_path)])
    assert code == 0
    for f in ["algorithm_performance_synthetic.csv", "detailed_results_synthetic.json",
              "portfolio_values_synthetic.csv", "portfolio_values_synthetic.png",
              "performance_metrics_synthetic.png"]:
        assert os.path.getsize(tmp_path / f) > 0
    detail = json.loads((tmp_path / "detailed_results_synthetic.json").read_text())
    assert detail["run"]["cost_bps"] == 5 and detail["run"]["n_assets"] == 30
    # 757 prices -> 756 relatives; window 10 + delay 1 leave 745 traded periods
    assert detail["run"]["n_trading_periods"] == 745 and detail["failed"] == {}
    curves = pd.read_csv(tmp_path / "portfolio_values_synthetic.csv", index_col=0)
    assert curves.shape == (746, 4) and (curves.iloc[0] == 1.0).all()
    table = pd.read_csv(tmp_path / "algorithm_performance_synthetic.csv")
    row = table.set_index("Algorithm").loc["CRP"]
    assert row["Total Return"] == pytest.approx(curves["CRP"].iloc[-1] - 1, abs=1e-5)
