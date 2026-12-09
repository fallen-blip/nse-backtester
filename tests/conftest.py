import numpy as np
import pandas as pd
import pytest

from nse_backtester.data import synthetic_prices


@pytest.fixture
def prices() -> pd.DataFrame:
    return synthetic_prices(n_stocks=12, n_days=900, seed=3)


def make_prices(columns: dict[str, list[float]], start: str = "2024-01-01") -> pd.DataFrame:
    n = len(next(iter(columns.values())))
    return pd.DataFrame(columns, index=pd.bdate_range(start, periods=n), dtype=float)


@pytest.fixture
def flat_then_jump() -> pd.DataFrame:
    # One stock, flat at 100, jumps 10% on day 5 (index 5), then flat again.
    values = [100.0] * 5 + [110.0] * 5
    return make_prices({"A": values})


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)
