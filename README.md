# Backtesting Engine — cross-asset momentum

A backtester written from scratch in Python (pandas, NumPy) to test a **time-series momentum**
strategy on a diversified set of ETFs (equities, bonds, gold, commodities, real estate), with
realistic frictions and an out-of-sample evaluation.

## The strategy

1. **Signal** — for each asset, look at its return over the past 12 months, skipping the most recent
   month (short-term returns tend to reverse). Positive → long, negative → short.
2. **Position sizing** — every asset gets a position inversely proportional to its recent volatility, so
   each one contributes the same risk (target 10 % annual volatility per asset, gross leverage capped at 2×).
3. **Execution** — positions are decided at the close of day *t* and earn the return of day *t+1*.

## What the engine handles

- **Transaction costs and slippage** in basis points of traded notional, charged on every change of position
- **No look-ahead bias** — enforced by construction (one-day lag) and checked by a unit test that changes
  future prices and verifies that past returns do not move
- **Metrics** — annualised return and volatility, Sharpe, Sortino, maximum drawdown, Calmar ratio, turnover
- **Walk-forward testing** — the lookback (3, 6 or 12 months) is chosen each year using only the previous
  three years, then applied to the next year. Only those unseen years are reported, which avoids
  overfitting the parameter to the whole history.
- **Benchmark** — equal-weight buy & hold of the same assets, over the same period

## Run it

```bash
pip install -r requirements.txt
python run_backtest.py                                    # downloads ETF prices from Yahoo Finance
python run_backtest.py --tickers SPY TLT GLD --start 2010-01-01 --cost-bps 10
python run_backtest.py --demo                             # simulated prices, works offline
pytest                                                    # unit tests
```

The script prints the performance table, the lookback chosen in each walk-forward window, and saves
`backtest_report.png` (equity curve and drawdowns) and `backtest_summary.csv`.

## Structure

```
backtester/
  data.py          price download (yfinance) and simulated prices
  strategy.py      momentum signal + volatility-targeted sizing
  engine.py        weights → daily P&L with costs and slippage
  metrics.py       Sharpe, Sortino, drawdown, Calmar…
  walk_forward.py  out-of-sample parameter selection
run_backtest.py    command-line entry point
tests/             unit tests (pytest)
```

## Limitations

Daily close-to-close execution, constant costs, no borrowing cost for short positions, and survivorship
of the chosen ETFs. Past performance of a backtest says little about the future.
