#!/usr/bin/env python
"""Regenerate data/synthetic_panel.csv, the simulated price panel used by the offline run.

The panel is NOT market data: 30 assets ("SYN01".."SYN30") over 757 business
days from a one-factor model with Student-t shocks and returns that are
independent over time (see traderules.data.make_synthetic_prices).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from traderules.data import SYNTHETIC_PANEL, make_synthetic_prices, save_price_csv

if __name__ == "__main__":
    prices = make_synthetic_prices(n_assets=30, n_days=756, seed=20250419, reversion=0.0)
    save_price_csv(prices, SYNTHETIC_PANEL)
    print(f"wrote {SYNTHETIC_PANEL}: {prices.shape[0]} dates x {prices.shape[1]} assets")
