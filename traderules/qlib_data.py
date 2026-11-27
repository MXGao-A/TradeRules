"""Reader for the public Qlib China A-share daily dataset (no ``qlib`` package needed).

The dataset is the archive Microsoft's Qlib / RD-Agent download with
``python -m qlib.run.get_data qlib_data --region cn`` (daily bars 1999-11 to
2020-09, about 3,900 stocks, prices adjusted for splits and dividends). A copy
is published at ``DATA_URL``; ``python scripts/download_qlib_data.py`` fetches
and unpacks it into ``~/.qlib/qlib_data/cn_data`` (about 200 MB).

On-disk layout::

    calendars/day.txt                 one trading date per line
    instruments/<market>.txt          CODE <tab> first_date <tab> last_date (one row per membership spell)
    features/<code>/<field>.day.bin   little-endian float32; element 0 is the calendar
                                      index of the first value, then one value per trading day

Index membership comes from the ``instruments`` spells, so a universe such as
``csi100`` is point-in-time: a stock is a member only between its entry and
exit dates.
"""
from __future__ import annotations

import os
import urllib.request
import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd

DATA_URL = "https://github.com/SunsetWolf/qlib_dataset/releases/download/v0/qlib_data_cn_1d_latest.zip"
DEFAULT_DIR = os.path.expanduser(os.environ.get("QLIB_CN_DATA", "~/.qlib/qlib_data/cn_data"))


@dataclass
class QlibPanel:
    close: pd.DataFrame       # adjusted close, date x stock (NaN when there is no bar)
    volume: pd.DataFrame      # adjusted volume (0 or NaN on suspended days)
    members: pd.DataFrame     # bool: index member on that date (point-in-time)
    benchmark: pd.Series      # benchmark index close
    market: str
    benchmark_code: str

    @property
    def traded(self) -> pd.DataFrame:
        """A bar with a price and non-zero volume exists on that date."""
        return self.close.notna() & (self.volume.fillna(0) > 0)


def download(target: str = DEFAULT_DIR, url: str = DATA_URL) -> str:
    """Download and unpack the dataset unless ``target`` already holds it.

    The archive is streamed to a temporary file next to ``target`` (not held
    in memory) and removed after unpacking.
    """
    import shutil
    import tempfile

    target = os.path.expanduser(target)
    if os.path.exists(os.path.join(target, "calendars", "day.txt")):
        print(f"dataset already present in {target}")
        return target
    os.makedirs(target, exist_ok=True)
    print(f"downloading {url} (about 200 MB) ...")
    fd, tmp = tempfile.mkstemp(suffix=".zip", dir=os.path.dirname(os.path.abspath(target)))
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url) as r:
            shutil.copyfileobj(r, out, length=1 << 20)
        with zipfile.ZipFile(tmp) as z:
            names = z.namelist()
            # the archive may wrap everything in one top-level folder
            marker = [n for n in names if n.endswith("calendars/day.txt")]
            prefix = marker[0][:-len("calendars/day.txt")] if marker else ""
            for name in names:
                if not name.startswith(prefix) or name.endswith("/"):
                    continue
                rel = name[len(prefix):]
                dest = os.path.abspath(os.path.join(target, rel))
                if not dest.startswith(os.path.abspath(target) + os.sep):
                    continue                        # ignore entries that would escape target
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                with z.open(name) as src, open(dest, "wb") as out:
                    shutil.copyfileobj(src, out)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    print(f"unpacked into {target}")
    return target


def read_calendar(root: str = DEFAULT_DIR) -> pd.DatetimeIndex:
    with open(os.path.join(root, "calendars", "day.txt")) as f:
        return pd.DatetimeIndex(pd.to_datetime([line.strip() for line in f if line.strip()]))


def read_bin(path: str, n_days: int) -> np.ndarray:
    """One field of one instrument as a float64 array aligned to the full calendar."""
    out = np.full(n_days, np.nan)
    if os.path.exists(path):
        raw = np.fromfile(path, dtype="<f4")
        if len(raw) > 1:
            first = int(raw[0])
            values = raw[1:1 + max(n_days - first, 0)]
            out[first:first + len(values)] = values
    return out


def read_spells(root: str, market: str) -> pd.DataFrame:
    """Membership spells of an index: columns ``code``, ``start``, ``end``."""
    spells = pd.read_csv(os.path.join(root, "instruments", f"{market.lower()}.txt"), sep="\t",
                         header=None, names=["code", "start", "end"], dtype=str)
    spells["start"] = pd.to_datetime(spells["start"])
    spells["end"] = pd.to_datetime(spells["end"])
    return spells


def load_panel(start: str, end: str, market: str = "csi100", benchmark: str = "SH000300",
               root: str = DEFAULT_DIR) -> QlibPanel:
    """Closes, volumes and point-in-time membership for every stock that was in
    ``market`` at some point between ``start`` and ``end`` (inclusive)."""
    root = os.path.expanduser(root)
    if not os.path.exists(os.path.join(root, "calendars", "day.txt")):
        raise FileNotFoundError(f"Qlib dataset not found in {root}; run python scripts/download_qlib_data.py "
                                f"or set QLIB_CN_DATA")
    calendar = read_calendar(root)
    lo, hi = calendar.searchsorted(pd.Timestamp(start)), calendar.searchsorted(pd.Timestamp(end), "right")
    if hi - lo < 2:
        raise ValueError(f"no trading days between {start} and {end} (data covers "
                         f"{calendar[0].date()} to {calendar[-1].date()})")
    dates = calendar[lo:hi]

    spells = read_spells(root, market)
    spells = spells[(spells["start"] <= dates[-1]) & (spells["end"] >= dates[0])]
    codes = sorted(spells["code"].unique())
    if not codes:
        raise ValueError(f"no {market} members between {start} and {end}")

    members = pd.DataFrame(False, index=dates, columns=codes)
    for code, s, e in spells.itertuples(index=False):
        members.loc[(dates >= s) & (dates <= e), code] = True

    n = len(calendar)
    feat = os.path.join(root, "features")
    close = {c: read_bin(os.path.join(feat, c.lower(), "close.day.bin"), n)[lo:hi] for c in codes}
    volume = {c: read_bin(os.path.join(feat, c.lower(), "volume.day.bin"), n)[lo:hi] for c in codes}
    bench = read_bin(os.path.join(feat, benchmark.lower(), "close.day.bin"), n)[lo:hi]
    return QlibPanel(close=pd.DataFrame(close, index=dates), volume=pd.DataFrame(volume, index=dates),
                     members=members, benchmark=pd.Series(bench, index=dates, name=benchmark),
                     market=market, benchmark_code=benchmark)


def close_relatives(close: pd.DataFrame, max_move: float = 0.22, max_gap: int = 5):
    """Close-to-close price relatives with impossible jumps neutralised.

    A missing close is carried forward, so the relative is 1 on days without a
    bar and the first bar after a gap carries the whole move. A-share daily
    price limits are +-10% (+-20% for a few boards from 2020-08), so a move of
    more than ``max_move`` between two bars at most ``max_gap`` trading days
    apart cannot be a real trade-to-trade return. In this dataset such moves
    are adjustment errors: ex-dividend / bonus-share days on which the
    adjustment ``factor`` was not updated (e.g. SH603259 and SZ002714 fall by
    27% and 41% on 2020-06-01) or isolated bad prints (SZ000792 at half its
    price on 2020-03-27 and 2020-03-30). Their relative is set to 1. Moves
    after a longer suspension are kept.

    Returns ``(relatives, jumps)``, both aligned to ``close`` (first row: 1 /
    False).
    """
    valid = close.notna().to_numpy()
    ff = close.ffill()
    rel = (ff / ff.shift(1)).to_numpy()
    rows = np.arange(len(close))[:, None].repeat(close.shape[1], axis=1).astype(float)
    last_bar = pd.DataFrame(np.where(valid, rows, np.nan)).ffill().shift(1).to_numpy()
    gap = rows - last_bar
    with np.errstate(invalid="ignore"):
        jumps = valid & (gap <= max_gap) & ((rel > 1.0 + max_move) | (rel < 1.0 - max_move))
    rel = np.where(jumps | ~np.isfinite(rel), 1.0, rel)
    return (pd.DataFrame(rel, index=close.index, columns=close.columns),
            pd.DataFrame(jumps, index=close.index, columns=close.columns))


def backtest_inputs(panel: QlibPanel, clean: bool = True):
    """Price relatives and the tradability masks in the engine's convention.

    Row ``t`` of every output belongs to the period that ends on ``dates[t]``
    (``relatives[t] = close[t] / close[t-1]``); the masks describe the day the
    period-``t`` portfolio is set up, the close of ``dates[t-1]``. Days
    without a bar have relative 1 (a held position is frozen at its last
    price) and are not tradable. With ``clean=True`` impossible jumps are
    neutralised and their day is not tradable (:func:`close_relatives`).
    """
    relatives, jumps = close_relatives(panel.close, max_move=0.22 if clean else np.inf)
    traded = panel.traded & ~jumps
    relatives = relatives.iloc[1:]
    members = panel.members.shift(1).iloc[1:].fillna(False).astype(bool)
    traded = traded.shift(1).iloc[1:].fillna(False).astype(bool)
    bench = panel.benchmark.ffill()
    bench_rel = (bench / bench.shift(1)).iloc[1:].fillna(1.0)
    return relatives, members, traded, bench_rel
