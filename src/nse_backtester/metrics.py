"""Performance and risk metrics on daily returns. 252 trading days a year."""

from __future__ import annotations

import numpy as np
import pandas as pd

DAYS = 252


def _daily_rf(rf: float) -> float:
    return (1 + rf) ** (1 / DAYS) - 1


def cagr(returns: pd.Series) -> float:
    """Compound annual growth rate."""
    if len(returns) == 0:
        return float("nan")
    growth = float((1 + returns).prod())
    years = len(returns) / DAYS
    return growth ** (1 / years) - 1 if growth > 0 else -1.0


def annual_volatility(returns: pd.Series) -> float:
    return float(returns.std(ddof=1) * np.sqrt(DAYS))


def sharpe(returns: pd.Series, rf: float = 0.06) -> float:
    """Average return above the risk-free rate, per unit of volatility, annualised."""
    excess = returns - _daily_rf(rf)
    sd = excess.std(ddof=1)
    return float(excess.mean() / sd * np.sqrt(DAYS)) if sd > 0 else float("nan")


def sortino(returns: pd.Series, rf: float = 0.06) -> float:
    """Like Sharpe, but only counts downside volatility (days below the risk-free rate)."""
    excess = returns - _daily_rf(rf)
    downside = np.sqrt((np.minimum(excess, 0.0) ** 2).mean())
    return float(excess.mean() / downside * np.sqrt(DAYS)) if downside > 0 else float("nan")


def drawdown(returns: pd.Series) -> pd.Series:
    """How far the portfolio is below its previous peak on each day (0 = at a new high)."""
    equity = (1 + returns).cumprod()
    return equity / equity.cummax() - 1


def max_drawdown(returns: pd.Series) -> float:
    return float(drawdown(returns).min()) if len(returns) else float("nan")


def beta(returns: pd.Series, benchmark: pd.Series) -> float:
    """Sensitivity to the benchmark: 1.0 moves one-for-one with the market."""
    df = pd.concat([returns, benchmark], axis=1, join="inner").dropna()
    var = df.iloc[:, 1].var()
    return float(df.cov().iloc[0, 1] / var) if var > 0 else float("nan")


def summary(
    returns: pd.Series,
    rf: float = 0.06,
    turnover: pd.Series | None = None,
    costs: pd.Series | None = None,
    exposure: pd.Series | None = None,
    benchmark: pd.Series | None = None,
) -> dict[str, float]:
    """The headline numbers for one strategy."""
    years = len(returns) / DAYS
    out = {
        "CAGR": cagr(returns),
        "Volatility": annual_volatility(returns),
        "Sharpe": sharpe(returns, rf),
        "Sortino": sortino(returns, rf),
        "Max drawdown": max_drawdown(returns),
    }
    out["Calmar"] = out["CAGR"] / abs(out["Max drawdown"]) if out["Max drawdown"] < 0 else float("nan")
    if turnover is not None:
        # One-way turnover: buying 100% and later selling 100% counts as 1x, not 2x.
        out["Turnover / yr"] = float(turnover.sum() / 2 / years) if years > 0 else float("nan")
    if costs is not None:
        out["Cost drag / yr"] = float(costs.sum() / years) if years > 0 else float("nan")
    if exposure is not None:
        out["Avg invested"] = float(exposure.mean())
    if benchmark is not None:
        out["Beta"] = beta(returns, benchmark)
    return out
