"""Strategies.

Each strategy turns prices into *target weights*: one row per rebalance date, one column per
stock. A row is decided using prices up to and including that day's close, and nothing later.
The engine then trades it after a delay (see ``engine.run_backtest``). Weights are long-only
and add up to at most 1; whatever is left is held as cash.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

Strategy = Callable[..., pd.DataFrame]


def rebalance_dates(index: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    """Last trading day of each week ("W") or month ("M") in the price index."""
    period = index.to_period("W-FRI" if freq == "W" else "M")
    last = index.to_series().groupby(period).max()
    return pd.DatetimeIndex(last.values)


def _equal_weight(selected: pd.DataFrame, denominator: pd.Series) -> pd.DataFrame:
    """Give each selected stock 1/denominator of the portfolio (rows with 0 picks stay in cash)."""
    w = selected.astype(float).div(denominator.replace(0, float("nan")), axis=0)
    return w.fillna(0.0)


def equal_weight(prices: pd.DataFrame, freq: str = "M") -> pd.DataFrame:
    """Hold every listed stock in equal weight, rebalanced monthly. The fair benchmark here."""
    dates = rebalance_dates(prices.index, freq)
    listed = prices.loc[dates].notna()
    return _equal_weight(listed, listed.sum(axis=1))


def ma_crossover(prices: pd.DataFrame, fast: int = 50, slow: int = 200, freq: str = "W") -> pd.DataFrame:
    """Trend following: hold a stock while its fast moving average is above its slow one.

    Each stock in an uptrend gets 1/N of the portfolio, where N is the number of listed stocks.
    So when most stocks are falling, most of the money sits in cash.
    """
    fast_ma = prices.rolling(fast, min_periods=fast).mean()
    slow_ma = prices.rolling(slow, min_periods=slow).mean()
    dates = rebalance_dates(prices.index, freq)
    uptrend = (fast_ma > slow_ma).loc[dates]
    eligible = slow_ma.loc[dates].notna()
    return _equal_weight(uptrend & eligible, eligible.sum(axis=1))


def momentum(
    prices: pd.DataFrame, lookback: int = 252, skip: int = 21, top_n: int = 10, freq: str = "M"
) -> pd.DataFrame:
    """Cross-sectional momentum: buy the ``top_n`` best performers over the past year, skipping
    the most recent month (the classic "12-1" signal), in equal weight. Rebalanced monthly."""
    past = prices.shift(skip)
    score = past / prices.shift(lookback) - 1
    dates = rebalance_dates(prices.index, freq)
    s = score.loc[dates]
    s = s.where(prices.loc[dates].notna())
    rank = s.rank(axis=1, ascending=False, method="first")
    picks = rank <= top_n
    n = picks.sum(axis=1).clip(upper=top_n)
    return _equal_weight(picks, n)


def mean_reversion(prices: pd.DataFrame, lookback: int = 5, bottom_n: int = 10, freq: str = "W") -> pd.DataFrame:
    """Short-term reversal: buy the ``bottom_n`` biggest losers of the past week, in equal weight,
    betting they bounce back. Rebalanced weekly, so it trades a lot."""
    score = prices / prices.shift(lookback) - 1
    dates = rebalance_dates(prices.index, freq)
    s = score.loc[dates].where(prices.loc[dates].notna())
    rank = s.rank(axis=1, ascending=True, method="first")
    picks = rank <= bottom_n
    n = picks.sum(axis=1).clip(upper=bottom_n)
    return _equal_weight(picks, n)


STRATEGIES: dict[str, Strategy] = {
    "equal_weight": equal_weight,
    "ma_crossover": ma_crossover,
    "momentum": momentum,
    "mean_reversion": mean_reversion,
}
