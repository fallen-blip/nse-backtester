"""Loading daily prices.

Prices come from Yahoo Finance through the open-source ``yfinance`` package and are cached
locally as CSV. Raw data is never committed to the repo: Yahoo's data is for personal use,
so anyone who runs the project downloads it themselves.

A synthetic generator is included so tests and demos run with no network.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

BENCHMARK = "^NSEI"  # Nifty 50 price index on Yahoo (excludes dividends)


def load_universe(path: str | Path) -> list[str]:
    """Read NSE symbols from the universe CSV and turn them into Yahoo tickers (e.g. TCS -> TCS.NS)."""
    df = pd.read_csv(path)
    return [f"{s.strip()}.NS" for s in df["symbol"]]


def _close_frame(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Pull the adjusted close columns out of a yfinance download, whatever its column layout."""
    if isinstance(raw.columns, pd.MultiIndex):
        level0 = raw.columns.get_level_values(0)
        close = raw["Close"] if "Close" in level0 else raw.xs("Close", axis=1, level=1)
    else:
        close = raw[["Close"]].rename(columns={"Close": tickers[0]})
    return close.reindex(columns=tickers)


def fetch_prices(
    tickers: list[str],
    start: str,
    end: str | None = None,
    cache_dir: str | Path = "data/cache",
    retries: int = 3,
) -> pd.DataFrame:
    """Download split- and dividend-adjusted daily closes, one column per ticker.

    Results are cached per ticker, so a second run makes no network calls.
    """
    import yfinance as yf  # optional dependency, imported only when needed

    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    frames: dict[str, pd.Series] = {}
    missing = []
    for t in tickers:
        f = cache / f"{t.replace('^', 'IDX_')}.csv"
        if f.exists():
            frames[t] = pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
        else:
            missing.append(t)

    for attempt in range(retries):
        if not missing:
            break
        raw = yf.download(missing, start=start, end=end, auto_adjust=True, progress=False, threads=False)
        if raw is None or raw.empty:
            time.sleep(5 * (attempt + 1))
            continue
        close = _close_frame(raw, missing)
        still_missing = []
        for t in missing:
            s = close[t].dropna() if t in close else pd.Series(dtype=float)
            if s.empty:
                still_missing.append(t)
                continue
            s.name = t
            s.to_frame().to_csv(cache / f"{t.replace('^', 'IDX_')}.csv")
            frames[t] = s
        missing = still_missing
        if missing:
            time.sleep(5 * (attempt + 1))

    if missing:
        print(f"Warning: no data for {', '.join(missing)}; they are left out.")
    prices = pd.DataFrame(frames).sort_index()
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    prices = prices.loc[prices.index >= pd.Timestamp(start)]
    if end:
        prices = prices.loc[prices.index < pd.Timestamp(end)]
    return prices[[t for t in tickers if t in prices.columns]]


def synthetic_prices(n_stocks: int = 20, n_days: int = 2520, seed: int = 7, start: str = "2015-01-01") -> pd.DataFrame:
    """Random-walk prices (geometric Brownian motion) with a common market factor.

    No real edge is built in, so any strategy should roughly break even before costs.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    market = rng.normal(0.0004, 0.010, n_days)
    rets = market[:, None] + rng.normal(0.0, 0.015, (n_days, n_stocks))
    prices = 100 * np.exp(np.cumsum(rets, axis=0))
    cols = [f"STOCK{i:02d}" for i in range(n_stocks)]
    return pd.DataFrame(prices, index=dates, columns=cols)
