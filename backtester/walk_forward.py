"""Walk-forward testing: choose parameters on the past, evaluate on the unseen future.

Picking the best lookback on the whole history and reporting its performance is
overfitting. Instead, for each test year we pick the lookback that had the best
Sharpe ratio over the previous `train_years`, and only record the following year.
"""
from __future__ import annotations

import pandas as pd

from .engine import Backtest
from .metrics import sharpe_ratio
from .strategy import momentum_strategy


def walk_forward(
    prices: pd.DataFrame,
    lookbacks: tuple[int, ...] = (63, 126, 252),
    train_years: int = 3,
    test_years: int = 1,
    cost_bps: float = 5.0,
    slippage_bps: float = 2.0,
) -> tuple[pd.Series, pd.DataFrame]:
    """Returns the stitched out-of-sample returns and the lookback chosen for each window."""
    bt = Backtest(prices, cost_bps, slippage_bps)
    # Signals only use past prices, so computing them on the full history is safe;
    # what must not see the future is the *choice* of lookback.
    all_returns = {lb: bt.run(momentum_strategy(prices, lb)).returns for lb in lookbacks}

    train_len, test_len = 252 * train_years, 252 * test_years
    warmup = max(lookbacks) + 60
    out, log = [], []
    start = warmup + train_len
    while start < len(prices):
        train = slice(start - train_len, start)
        test = slice(start, min(start + test_len, len(prices)))
        scores = {lb: sharpe_ratio(r.iloc[train]) for lb, r in all_returns.items()}
        best = max(scores, key=lambda k: scores[k])
        out.append(all_returns[best].iloc[test])
        log.append({"test_start": prices.index[test.start], "lookback": best, "train_sharpe": scores[best]})
        start += test_len
    return pd.concat(out), pd.DataFrame(log)
