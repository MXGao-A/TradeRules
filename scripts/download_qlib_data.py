#!/usr/bin/env python
"""Download the public Qlib China A-share daily dataset (about 200 MB) into
``~/.qlib/qlib_data/cn_data`` (or the folder given as the first argument, or
``$QLIB_CN_DATA``). Does nothing if the folder already holds the data.

Source: https://github.com/SunsetWolf/qlib_dataset/releases (the archive
Microsoft Qlib / RD-Agent use). The data is not redistributed in this repo.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from traderules.qlib_data import DEFAULT_DIR, download

if __name__ == "__main__":
    download(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DIR)
