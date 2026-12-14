"""Performance and risk metrics for a series of daily returns."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def annualised_return(r: pd.Series) -> float:
    growth = (1 + r).prod()
    years = len(r) / TRADING_DAYS
    return float(growth ** (1 / years) - 1) if years > 0 and growth > 0 else float("nan")


def annualised_volatility(r: pd.Series) -> float:
    return float(r.std() * np.sqrt(TRADING_DAYS))


def sharpe_ratio(r: pd.Series, risk_free: float = 0.0) -> float:
    excess = r - risk_free / TRADING_DAYS
    sd = excess.std()
    return float(excess.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else float("nan")


def sortino_ratio(r: pd.Series, risk_free: float = 0.0) -> float:
    """Like Sharpe, but only penalises downside volatility."""
    excess = r - risk_free / TRADING_DAYS
    downside = np.sqrt((np.minimum(excess, 0) ** 2).mean())
    return float(excess.mean() / downside * np.sqrt(TRADING_DAYS)) if downside > 0 else float("nan")


def drawdown(r: pd.Series) -> pd.Series:
    equity = (1 + r).cumprod()
    return equity / equity.cummax() - 1


def max_drawdown(r: pd.Series) -> float:
    return float(drawdown(r).min())


def calmar_ratio(r: pd.Series) -> float:
    mdd = max_drawdown(r)
    return annualised_return(r) / abs(mdd) if mdd < 0 else float("nan")


def performance_summary(r: pd.Series) -> dict:
    r = r.dropna()
    return {
        "annual_return": annualised_return(r),
        "annual_volatility": annualised_volatility(r),
        "sharpe": sharpe_ratio(r),
        "sortino": sortino_ratio(r),
        "max_drawdown": max_drawdown(r),
        "calmar": calmar_ratio(r),
    }
