"""The backtest engine.

How a trade happens:

1. A strategy decides target weights at the close of day t, using prices up to day t.
2. The engine trades to those weights at the close of day t + ``lag`` (default: the next day).
   This delay is what keeps tomorrow's information out of today's decision.
3. From then on the holdings move with prices (they "drift") until the next rebalance.
4. Every rebalance pays costs on the value traded: ``cost_bps`` (taxes, fees) plus ``slippage_bps``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    returns: pd.Series  # daily portfolio returns after costs
    gross_returns: pd.Series  # daily portfolio returns before costs
    turnover: pd.Series  # sum of |weight change| on each trade day (buying 100% from cash = 1.0)
    costs: pd.Series  # cost paid each day, as a fraction of the portfolio
    exposure: pd.Series  # fraction of the portfolio in stocks at each close
    weights: pd.DataFrame  # holdings at each close, after any trade


def run_backtest(
    prices: pd.DataFrame,
    target_weights: pd.DataFrame,
    cost_bps: float = 12.0,
    slippage_bps: float = 5.0,
    lag: int = 1,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
) -> BacktestResult:
    """Simulate a long-only portfolio day by day, starting fully in cash at ``start``.

    ``target_weights`` can be computed on the whole price history: each row only uses past data,
    so evaluating a later window of it is still free of lookahead.
    """
    if lag < 1:
        raise ValueError("lag must be at least 1 day, otherwise the strategy trades on prices it can't know yet")
    prices = prices.sort_index()
    rets = prices.pct_change(fill_method=None).fillna(0.0)
    tw = target_weights.reindex(columns=prices.columns).fillna(0.0)

    # Map each signal date to the trading day the trade actually happens.
    pos = prices.index.get_indexer(tw.index)
    exec_pos = pos + lag
    valid = (pos >= 0) & (exec_pos < len(prices.index))
    trades = pd.DataFrame(tw.values[valid], index=prices.index[exec_pos[valid]], columns=tw.columns)
    trades = trades[~trades.index.duplicated(keep="last")]

    window = prices.index
    if start is not None:
        window = window[window >= pd.Timestamp(start)]
    if end is not None:
        window = window[window <= pd.Timestamp(end)]

    r = rets.loc[window].to_numpy()
    tradeable = prices.loc[window].notna().to_numpy()
    trade_rows = {d: i for i, d in enumerate(window)}
    trade_at = {trade_rows[d]: trades.loc[d].to_numpy() for d in trades.index if d in trade_rows}
    cost_rate = (cost_bps + slippage_bps) / 1e4

    n_days, n_assets = r.shape
    w = np.zeros(n_assets)
    gross = np.zeros(n_days)
    net = np.zeros(n_days)
    turnover = np.zeros(n_days)
    exposure = np.zeros(n_days)
    held = np.zeros((n_days, n_assets))
    for i in range(n_days):
        # 1. Yesterday's holdings earn today's return, then drift with prices.
        port_r = float(w @ r[i])
        gross[i] = port_r
        if 1 + port_r > 0:
            w = w * (1 + r[i]) / (1 + port_r)
        # 2. Trade to the new targets at today's close, if a trade is due.
        if i in trade_at:
            target = np.where(tradeable[i], trade_at[i], 0.0)
            traded = float(np.abs(target - w).sum())
            turnover[i] = traded
            w = target
        net[i] = gross[i] - turnover[i] * cost_rate
        exposure[i] = w.sum()
        held[i] = w

    idx = pd.DatetimeIndex(window)
    return BacktestResult(
        returns=pd.Series(net, index=idx, name="net"),
        gross_returns=pd.Series(gross, index=idx, name="gross"),
        turnover=pd.Series(turnover, index=idx, name="turnover"),
        costs=pd.Series(turnover * cost_rate, index=idx, name="costs"),
        exposure=pd.Series(exposure, index=idx, name="exposure"),
        weights=pd.DataFrame(held, index=idx, columns=prices.columns),
    )


def buy_and_hold(series: pd.Series, start=None, end=None) -> pd.Series:
    """Daily returns of simply holding one price series (used for the Nifty 50 index)."""
    s = series.dropna()
    if start is not None:
        s = s.loc[s.index >= pd.Timestamp(start)]
    if end is not None:
        s = s.loc[s.index <= pd.Timestamp(end)]
    return s.pct_change(fill_method=None).fillna(0.0)
