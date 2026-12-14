"""Price data: download from Yahoo Finance, or simulate for tests and offline demos."""
from __future__ import annotations

import numpy as np
import pandas as pd


def load_prices(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Daily adjusted close prices, one column per ticker (requires `yfinance`)."""
    import yfinance as yf

    data = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    prices = data["Close"] if isinstance(data.columns, pd.MultiIndex) else data[["Close"]]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    prices = prices.dropna(how="all").ffill()
    if prices.empty:
        raise RuntimeError("No data downloaded - check the tickers and your connection.")
    return prices


def simulate_prices(n_assets: int = 4, n_days: int = 2520, seed: int = 0) -> pd.DataFrame:
    """Geometric Brownian motions with slowly changing drifts (so trends exist to be found)."""
    rng = np.random.default_rng(seed)
    dt = 1 / 252
    vols = rng.uniform(0.10, 0.30, n_assets)
    # drift follows a slow random walk -> persistent up and down trends
    drifts = np.cumsum(rng.normal(0, 0.02, (n_days, n_assets)), axis=0) * 0.1 + 0.05
    shocks = rng.standard_normal((n_days, n_assets))
    log_ret = (drifts - 0.5 * vols**2) * dt + vols * np.sqrt(dt) * shocks
    prices = 100 * np.exp(np.cumsum(log_ret, axis=0))
    index = pd.bdate_range("2015-01-01", periods=n_days)
    return pd.DataFrame(prices, index=index, columns=[f"ASSET_{i}" for i in range(n_assets)])
