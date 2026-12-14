"""Cross-asset time-series momentum with volatility-targeted position sizing."""
from __future__ import annotations

import numpy as np
import pandas as pd


def momentum_signal(prices: pd.DataFrame, lookback: int = 252, skip: int = 21) -> pd.DataFrame:
    """+1 if the asset went up over the lookback window (skipping the last month), -1 otherwise.

    Skipping the most recent month is standard: very short-term returns tend to reverse.
    """
    past_return = prices.shift(skip) / prices.shift(lookback) - 1
    return np.sign(past_return)


def volatility_target_weights(
    prices: pd.DataFrame,
    signal: pd.DataFrame,
    target_vol: float = 0.10,
    vol_window: int = 60,
    max_leverage: float = 2.0,
) -> pd.DataFrame:
    """Size each position so that every asset contributes the same risk.

    weight_i = signal_i * (target_vol / realised_vol_i) / n_assets
    A calm asset gets a bigger position than a volatile one. Gross exposure is capped.
    """
    returns = prices.pct_change()
    realised_vol = returns.rolling(vol_window).std() * np.sqrt(252)
    n_assets = prices.shape[1]
    weights = signal * (target_vol / realised_vol) / n_assets
    gross = weights.abs().sum(axis=1)
    scale = (max_leverage / gross).clip(upper=1.0)
    return weights.mul(scale, axis=0).fillna(0.0)


def momentum_strategy(prices: pd.DataFrame, lookback: int = 252, **sizing) -> pd.DataFrame:
    """Target weights of the full strategy (signal + sizing)."""
    return volatility_target_weights(prices, momentum_signal(prices, lookback), **sizing)
