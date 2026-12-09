"""Data quality checks run before any backtest.

Bad prices make fake profits, so the checks are reported next to the results.
"""

from __future__ import annotations

import pandas as pd


def check_prices(prices: pd.DataFrame, jump_threshold: float = 0.35) -> pd.DataFrame:
    """One row per ticker: first date, coverage, gaps, and suspicious one-day moves.

    A one-day move above ``jump_threshold`` (35%) often means an unadjusted split or bonus issue.
    """
    rows = []
    for t in prices.columns:
        s = prices[t]
        first = s.first_valid_index()
        live = s.loc[first:] if first is not None else s.iloc[0:0]
        rets = live.pct_change(fill_method=None).dropna()
        rows.append(
            {
                "ticker": t,
                "first_date": first.date() if first is not None else None,
                "days": int(live.notna().sum()),
                "missing_after_listing": int(live.isna().sum()),
                "non_positive": int((live <= 0).sum()),
                "big_jumps": int((rets.abs() > jump_threshold).sum()),
            }
        )
    return pd.DataFrame(rows).set_index("ticker")


def big_moves(prices: pd.DataFrame, jump_threshold: float = 0.35) -> pd.DataFrame:
    """Every one-day move above the threshold, with its date, so each can be checked by hand."""
    rets = prices.pct_change(fill_method=None)
    stacked = rets.stack()
    out = stacked[stacked.abs() > jump_threshold].rename("move").reset_index()
    out.columns = ["date", "ticker", "move"]
    out["date"] = out["date"].dt.date
    return out.sort_values(["ticker", "date"]).reset_index(drop=True)


def apply_adjustments(prices: pd.DataFrame, adjustments: pd.DataFrame) -> pd.DataFrame:
    """Remove known price jumps that are not real gains or losses (demergers, data errors).

    For each (ticker, date) the prices *before* that date are scaled so the day's move becomes 0%.
    This is the usual back-adjustment: it assumes a shareholder kept the value of any shares
    received in a demerger, instead of booking a fake loss.
    """
    p = prices.copy()
    for _, row in adjustments.iterrows():
        t, day = row["ticker"], pd.Timestamp(row["date"])
        if t not in p.columns or day not in p.index:
            continue
        s = p[t]
        before = s.loc[: day - pd.Timedelta(days=1)].dropna()
        if before.empty or pd.isna(s.loc[day]):
            continue
        factor = s.loc[day] / before.iloc[-1]
        p.loc[p.index < day, t] = s.loc[s.index < day] * factor
    return p


def clean_prices(prices: pd.DataFrame, max_fill_days: int = 5) -> pd.DataFrame:
    """Drop non-positive prices and carry the last price over short gaps (at most ``max_fill_days``).

    Before a stock lists, its prices stay empty, so it can't be bought before it existed.
    """
    p = prices.where(prices > 0)
    return p.ffill(limit=max_fill_days)
