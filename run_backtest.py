"""Run the momentum backtest and save a report.

    python run_backtest.py                                  # default ETF universe (needs internet)
    python run_backtest.py --tickers SPY TLT GLD --start 2010-01-01
    python run_backtest.py --demo                           # simulated prices, works offline
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from backtester import Backtest, performance_summary
from backtester.data import load_prices, simulate_prices
from backtester.metrics import drawdown
from backtester.strategy import momentum_strategy
from backtester.walk_forward import walk_forward

# Equities, bonds, commodities, gold, real estate: momentum works best across asset classes
DEFAULT_TICKERS = ["SPY", "EFA", "EEM", "TLT", "IEF", "GLD", "DBC", "VNQ"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    ap.add_argument("--start", default="2007-01-01")
    ap.add_argument("--lookback", type=int, default=252)
    ap.add_argument("--cost-bps", type=float, default=5.0)
    ap.add_argument("--slippage-bps", type=float, default=2.0)
    ap.add_argument("--demo", action="store_true", help="use simulated prices")
    args = ap.parse_args()

    prices = simulate_prices() if args.demo else load_prices(args.tickers, args.start)
    bt = Backtest(prices, args.cost_bps, args.slippage_bps)

    strat = bt.run(momentum_strategy(prices, args.lookback))
    benchmark = prices.pct_change().fillna(0).mean(axis=1)          # equal-weight buy & hold
    oos, choices = walk_forward(prices, cost_bps=args.cost_bps, slippage_bps=args.slippage_bps)

    start = oos.index[0]                                             # compare on the same period
    table = pd.DataFrame({
        "Momentum (fixed lookback)": performance_summary(strat.returns[start:]),
        "Momentum (walk-forward)": performance_summary(oos),
        "Equal-weight buy & hold": performance_summary(benchmark[start:]),
    }).T
    pd.set_option("display.float_format", "{:.3f}".format)
    pd.set_option("display.width", 200)
    print(table.to_string())
    print("\nLookback chosen in each walk-forward window:\n", choices.to_string(index=False))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, height_ratios=[3, 1])
    for name, r in [("Momentum (walk-forward)", oos), ("Equal-weight buy & hold", benchmark[start:])]:
        ax1.plot((1 + r).cumprod(), label=name)
        ax2.plot(drawdown(r), label=name)
    ax1.set_yscale("log"); ax1.set_title("Growth of 1"); ax1.legend()
    ax2.set_title("Drawdown")
    fig.tight_layout(); fig.savefig("backtest_report.png", dpi=120)
    table.to_csv("backtest_summary.csv")
    print("\nSaved backtest_report.png and backtest_summary.csv")


if __name__ == "__main__":
    main()
