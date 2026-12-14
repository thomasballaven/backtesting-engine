import numpy as np
import pandas as pd
import pytest

from backtester import Backtest
from backtester.data import simulate_prices
from backtester.metrics import max_drawdown, sharpe_ratio
from backtester.strategy import momentum_strategy
from backtester.walk_forward import walk_forward


def test_no_costs_buy_and_hold_matches_asset():
    prices = simulate_prices(1, 500)
    weights = pd.DataFrame(1.0, index=prices.index, columns=prices.columns)
    res = Backtest(prices, 0, 0).run(weights)
    expected = prices.iloc[-1, 0] / prices.iloc[0, 0]   # bought at the close of day 0
    assert res.equity.iloc[-1] == pytest.approx(expected)


def test_costs_reduce_returns():
    prices = simulate_prices(3, 800)
    w = momentum_strategy(prices, 126)
    free = Backtest(prices, 0, 0).run(w).returns.sum()
    paid = Backtest(prices, 10, 5).run(w).returns.sum()
    assert paid < free


def test_no_look_ahead():
    """Changing a future price must not change any past strategy return."""
    prices = simulate_prices(3, 800)
    base = Backtest(prices).run(momentum_strategy(prices, 126)).returns
    shocked = prices.copy()
    shocked.iloc[600:] *= 1.5
    after = Backtest(shocked).run(momentum_strategy(shocked, 126)).returns
    pd.testing.assert_series_equal(base.iloc[:600], after.iloc[:600])


def test_metrics_on_known_series():
    r = pd.Series([0.1, -0.5, 0.2])
    assert max_drawdown(r) == pytest.approx(-0.5)
    assert np.isnan(sharpe_ratio(pd.Series([0.0, 0.0])))


def test_walk_forward_is_out_of_sample():
    prices = simulate_prices(4, 2000)
    oos, log = walk_forward(prices, lookbacks=(63, 126), train_years=2)
    assert oos.index.min() > prices.index[126 + 60 + 2 * 252 - 1]
    assert oos.index.is_unique and len(log) >= 1
