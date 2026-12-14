"""Turns target weights into a daily P&L, with transaction costs and slippage.

Key rule against look-ahead bias: weights computed with the close of day t are only
traded at the close of day t and earn the return of day t+1 (hence `weights.shift(1)`).
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .metrics import performance_summary


@dataclass
class BacktestResult:
    returns: pd.Series          # net daily strategy returns
    gross_returns: pd.Series    # before costs
    weights: pd.DataFrame       # positions actually held each day
    turnover: pd.Series         # sum of |weight changes| each day
    costs: pd.Series            # cost paid each day (as a return)

    @property
    def equity(self) -> pd.Series:
        return (1 + self.returns).cumprod()

    def summary(self) -> dict:
        s = performance_summary(self.returns)
        s["avg_annual_turnover"] = float(self.turnover.mean() * 252)
        s["total_costs"] = float(self.costs.sum())
        return s


class Backtest:
    """Vectorised daily backtest.

    Parameters
    ----------
    cost_bps : commission per unit of traded notional, in basis points.
    slippage_bps : extra cost for crossing the spread / moving the price, in basis points.
    """

    def __init__(self, prices: pd.DataFrame, cost_bps: float = 5.0, slippage_bps: float = 2.0):
        self.prices = prices.sort_index()
        self.cost_rate = (cost_bps + slippage_bps) / 10_000

    def run(self, target_weights: pd.DataFrame) -> BacktestResult:
        target_weights = target_weights.reindex_like(self.prices).fillna(0.0)
        asset_returns = self.prices.pct_change().fillna(0.0)

        held = target_weights.shift(1).fillna(0.0)          # decided yesterday, held today
        gross = (held * asset_returns).sum(axis=1)

        turnover = target_weights.diff().abs().sum(axis=1)
        turnover.iloc[0] = target_weights.iloc[0].abs().sum()
        costs = turnover * self.cost_rate  # trade happens at today's close, cost paid today

        net = gross - costs
        return BacktestResult(net, gross, held, turnover, costs)
