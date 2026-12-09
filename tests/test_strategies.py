import numpy as np
import pandas as pd
import pytest

from nse_backtester.engine import run_backtest
from nse_backtester.metrics import cagr
from nse_backtester.strategies import STRATEGIES, ma_crossover, momentum, rebalance_dates


@pytest.mark.parametrize("name", list(STRATEGIES))
def test_weights_are_long_only_and_at_most_fully_invested(prices, name):
    w = STRATEGIES[name](prices)
    assert (w >= 0).all().all()
    assert (w.sum(axis=1) <= 1 + 1e-9).all()


@pytest.mark.parametrize("name", list(STRATEGIES))
def test_signals_do_not_change_when_future_prices_change(prices, name):
    # Changing prices after a date must not change any weight decided on or before it.
    cut = prices.index[600]
    shocked = prices.copy()
    shocked.loc[shocked.index > cut] *= np.linspace(0.5, 2.0, len(shocked.columns))
    a = STRATEGIES[name](prices).loc[:cut]
    b = STRATEGIES[name](shocked).loc[:cut]
    pd.testing.assert_frame_equal(a, b)


def test_momentum_picks_the_strongest_trends():
    idx = pd.bdate_range("2020-01-01", periods=400)
    growth = np.arange(1, 7) * 0.0005  # stock F grows fastest, A slowest
    prices = pd.DataFrame(100 * np.exp(np.outer(np.arange(400), growth)), index=idx, columns=list("ABCDEF"))
    w = momentum(prices, lookback=252, skip=21, top_n=2).iloc[-1]
    assert set(w[w > 0].index) == {"E", "F"}
    assert w.sum() == pytest.approx(1.0)


def test_ma_crossover_goes_to_cash_in_a_downtrend():
    idx = pd.bdate_range("2020-01-01", periods=400)
    falling = pd.DataFrame({"A": np.linspace(200, 100, 400), "B": np.linspace(150, 60, 400)}, index=idx)
    assert ma_crossover(falling).iloc[-1].sum() == 0


def test_rebalance_dates_are_month_ends(prices):
    dates = rebalance_dates(prices.index, "M")
    assert all(d in prices.index for d in dates)
    assert len(dates) == len(set(zip(prices.index.year, prices.index.month, strict=True)))


def test_no_edge_on_random_walks():
    # Placebo test: on prices with no pattern, no strategy should beat equal weight by much before costs.
    from nse_backtester.data import synthetic_prices

    gaps = []
    for seed in range(4):
        p = synthetic_prices(n_stocks=20, n_days=1500, seed=seed)
        base = cagr(run_backtest(p, STRATEGIES["equal_weight"](p), cost_bps=0, slippage_bps=0).gross_returns)
        for name in ["momentum", "mean_reversion"]:
            r = run_backtest(p, STRATEGIES[name](p), cost_bps=0, slippage_bps=0).gross_returns
            gaps.append(cagr(r) - base)
    assert abs(np.mean(gaps)) < 0.03
