"""Walk-forward testing: pick parameters on the past, then test them on the next, unseen year.

For each year Y from ``first_test_year`` on:
  - train window: the ``train_years`` years before Y
  - choose the parameter set with the best Sharpe in the train window
  - run that one parameter set on year Y and keep only Y's returns

Joining the test years gives an out-of-sample track record. If it is much worse than the
in-sample numbers, the parameters were fitted to noise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import pandas as pd

from .engine import run_backtest
from .metrics import sharpe
from .strategies import STRATEGIES

PARAM_GRIDS: dict[str, dict[str, list]] = {
    "ma_crossover": {"fast": [20, 50], "slow": [100, 200]},
    "momentum": {"lookback": [126, 252], "top_n": [5, 10, 15]},
    "mean_reversion": {"lookback": [5, 10, 21], "bottom_n": [5, 10]},
}


def param_sets(grid: dict[str, list]) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, values, strict=True)) for values in product(*(grid[k] for k in keys))]


@dataclass
class WalkForwardResult:
    returns: pd.Series  # stitched out-of-sample daily returns, after costs
    turnover: pd.Series
    costs: pd.Series
    exposure: pd.Series
    folds: pd.DataFrame = field(default_factory=pd.DataFrame)  # one row per test year


def walk_forward(
    prices: pd.DataFrame,
    strategy: str,
    grid: dict[str, list] | None = None,
    train_years: int = 3,
    first_test_year: int | None = None,
    rf: float = 0.06,
    **engine_kwargs,
) -> WalkForwardResult:
    grid = grid or PARAM_GRIDS[strategy]
    fn = STRATEGIES[strategy]
    candidates = param_sets(grid)
    # Each row of target weights only looks backwards, so it is safe to compute them once on all data.
    weights = {i: fn(prices, **p) for i, p in enumerate(candidates)}

    years = sorted(set(prices.index.year))
    first_test_year = first_test_year or years[0] + train_years
    parts: dict[str, list[pd.Series]] = {"returns": [], "turnover": [], "costs": [], "exposure": []}
    folds = []
    for year in [y for y in years if y >= first_test_year]:
        train_start = pd.Timestamp(year - train_years, 1, 1)
        train_end = pd.Timestamp(year - 1, 12, 31)
        test_start, test_end = pd.Timestamp(year, 1, 1), pd.Timestamp(year, 12, 31)

        scores = {
            i: sharpe(run_backtest(prices, w, start=train_start, end=train_end, **engine_kwargs).returns, rf)
            for i, w in weights.items()
        }
        best = max(scores, key=lambda i: scores[i] if scores[i] == scores[i] else float("-inf"))
        test = run_backtest(prices, weights[best], start=test_start, end=test_end, **engine_kwargs)
        for key in parts:
            parts[key].append(getattr(test, key))
        folds.append(
            {
                "test_year": year,
                "train": f"{year - train_years}-{year - 1}",
                "chosen": ", ".join(f"{k}={v}" for k, v in candidates[best].items()),
                "train_sharpe": scores[best],
                "test_sharpe": sharpe(test.returns, rf),
                "test_return": float((1 + test.returns).prod() - 1),
            }
        )

    def join(key: str) -> pd.Series:
        return pd.concat(parts[key]) if parts[key] else pd.Series(dtype=float)

    return WalkForwardResult(
        returns=join("returns"),
        turnover=join("turnover"),
        costs=join("costs"),
        exposure=join("exposure"),
        folds=pd.DataFrame(folds),
    )
