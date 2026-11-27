"""The Qlib file reader, on a tiny dataset written in the same on-disk format."""
import numpy as np
import pandas as pd
import pytest

from traderules import qlib_data as qd

DATES = pd.bdate_range("2020-01-01", periods=8)


def write_bin(path, first, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.concatenate([[first], values]).astype("<f4").tofile(path)


@pytest.fixture
def root(tmp_path):
    (tmp_path / "calendars").mkdir()
    (tmp_path / "calendars" / "day.txt").write_text("\n".join(str(d.date()) for d in DATES) + "\n")
    (tmp_path / "instruments").mkdir()
    # AAA is a member throughout; BBB joins on day 3; CCC leaves after day 4
    (tmp_path / "instruments" / "csi300.txt").write_text(
        f"SH000001\t{DATES[0].date()}\t{DATES[-1].date()}\n"
        f"SZ000002\t{DATES[3].date()}\t{DATES[-1].date()}\n"
        f"SH000003\t{DATES[0].date()}\t{DATES[4].date()}\n")
    f = tmp_path / "features"
    write_bin(f / "sh000001" / "close.day.bin", 0, [10, 11, 12, 12, 13, 14, 15, 16])
    write_bin(f / "sh000001" / "volume.day.bin", 0, [1] * 8)
    # SZ000002 listed on day 2 (first value at calendar index 2), suspended on day 5
    write_bin(f / "sz000002" / "close.day.bin", 2, [20, 21, 22, np.nan, 23, 24])
    write_bin(f / "sz000002" / "volume.day.bin", 2, [1, 1, 1, 0, 1, 1])
    # SH000003 has a bad print on day 3 (-50%, impossible under a 10% limit)
    write_bin(f / "sh000003" / "close.day.bin", 0, [30, 30, 30, 15, 30, 31, 32, 33])
    write_bin(f / "sh000003" / "volume.day.bin", 0, [1] * 8)
    write_bin(f / "sh000300" / "close.day.bin", 0, [100, 101, 102, 103, 104, 105, 106, 107])
    return str(tmp_path)


def test_read_bin_aligns_to_calendar(root):
    out = qd.read_bin(f"{root}/features/sz000002/close.day.bin", len(DATES))
    assert np.isnan(out[:2]).all()
    assert out[2] == 20 and np.isnan(out[5]) and out[7] == 24
    assert np.isnan(qd.read_bin(f"{root}/features/missing/close.day.bin", 4)).all()


def test_membership_is_point_in_time(root):
    panel = qd.load_panel(str(DATES[0].date()), str(DATES[-1].date()), market="csi300", root=root)
    m = panel.members
    assert list(m.columns) == ["SH000001", "SH000003", "SZ000002"]
    assert m["SH000001"].all()
    assert not m["SZ000002"].iloc[:3].any() and m["SZ000002"].iloc[3:].all()
    assert m["SH000003"].iloc[:5].all() and not m["SH000003"].iloc[5:].any()
    assert panel.benchmark.iloc[-1] == 107


def test_backtest_inputs_timing_and_cleaning(root):
    panel = qd.load_panel(str(DATES[0].date()), str(DATES[-1].date()), market="csi300", root=root)
    rel, members, traded, bench = qd.backtest_inputs(panel)
    assert rel.index[0] == DATES[1] and len(rel) == 7
    # relatives[t] = close[t] / close[t-1]
    assert rel.loc[DATES[1], "SH000001"] == pytest.approx(1.1)
    # the masks of row t describe day t-1, on which the period-t book is set up
    assert not members.loc[DATES[3], "SZ000002"] and members.loc[DATES[4], "SZ000002"]
    assert members.loc[DATES[5], "SH000003"] and not members.loc[DATES[6], "SH000003"]
    # before listing: relative 1, not tradable
    assert rel.loc[DATES[1], "SZ000002"] == 1.0 and not traded.loc[DATES[2], "SZ000002"]
    assert traded.loc[DATES[3], "SZ000002"]
    # suspended on day 5: relative 1 that day, the move lands on day 6, not tradable on day 5
    assert rel.loc[DATES[5], "SZ000002"] == 1.0
    assert rel.loc[DATES[6], "SZ000002"] == pytest.approx(23 / 22)
    assert not traded.loc[DATES[6], "SZ000002"]
    # the bad print on day 3 and the rebound on day 4 are neutralised and not tradable
    assert rel.loc[DATES[3], "SH000003"] == 1.0 and rel.loc[DATES[4], "SH000003"] == 1.0
    assert not traded.loc[DATES[4], "SH000003"] and not traded.loc[DATES[5], "SH000003"]
    assert bench.loc[DATES[1]] == pytest.approx(1.01)


def test_cli_on_qlib_layout_with_split(root, tmp_path):
    import run_backtest
    out = tmp_path / "out"
    code = run_backtest.main(["--dataset", "csi300", "--qlib-dir", root, "--universe", "daily",
                              "--algos", "CRP,UBAH", "--window", "2", "--delay", "1", "--warmup", "0",
                              "--split", str(DATES[5].date()), "--out", str(out), "--quiet"])
    assert code == 0
    split = pd.read_csv(out / "in_vs_out_of_sample_csi300.csv")
    assert set(split["Algorithm"]) == {"CRP", "UBAH", "SH000300 (index)"}
