import numpy as np
import pandas as pd
import pytest

from nse_backtester.engine import run_backtest
from tests.conftest import make_prices


def weights_on(prices: pd.DataFrame, day: int, w: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame([w], index=[prices.index[day]])


def test_signal_cannot_earn_the_move_it_saw(flat_then_jump):
    # Deciding to buy at the close of the jump day must not capture the jump.
    p = flat_then_jump
    res = run_backtest(p, weights_on(p, 5, {"A": 1.0}), cost_bps=0, slippage_bps=0)
    assert res.gross_returns.sum() == pytest.approx(0.0)


def test_signal_before_the_move_trades_next_day(flat_then_jump):
    p = flat_then_jump
    # Signal on day 3, trade at the close of day 4, so the day-5 jump is earned.
    res = run_backtest(p, weights_on(p, 3, {"A": 1.0}), cost_bps=0, slippage_bps=0)
    assert res.gross_returns.iloc[5] == pytest.approx(0.10)
    # With a 2-day lag the trade happens at the close of day 5, after the jump.
    late = run_backtest(p, weights_on(p, 3, {"A": 1.0}), cost_bps=0, slippage_bps=0, lag=2)
    assert late.gross_returns.sum() == pytest.approx(0.0)


def test_lag_of_zero_is_refused(flat_then_jump):
    with pytest.raises(ValueError):
        run_backtest(flat_then_jump, weights_on(flat_then_jump, 3, {"A": 1.0}), lag=0)


def test_costs_charged_on_value_traded():
    p = make_prices({"A": [100.0] * 6})
    res = run_backtest(p, weights_on(p, 1, {"A": 1.0}), cost_bps=10, slippage_bps=5)
    # Buying 100% from cash at the close of day 2 costs 15 bps that day.
    assert res.turnover.iloc[2] == pytest.approx(1.0)
    assert res.returns.iloc[2] == pytest.approx(-0.0015)
    assert res.returns.drop(p.index[2]).sum() == pytest.approx(0.0)


def test_buy_and_hold_matches_price_change():
    values = [100, 101, 99, 105, 110, 108, 120]
    p = make_prices({"A": values})
    res = run_backtest(p, weights_on(p, 0, {"A": 1.0}), cost_bps=0, slippage_bps=0)
    growth = (1 + res.returns).prod()
    assert growth == pytest.approx(120 / 101)  # bought at the close of day 1


def test_holdings_drift_between_rebalances():
    p = make_prices({"A": [100, 100, 200, 200], "B": [100, 100, 100, 100]})
    res = run_backtest(p, weights_on(p, 0, {"A": 0.5, "B": 0.5}), cost_bps=0, slippage_bps=0)
    final = res.weights.iloc[-1]
    assert final["A"] == pytest.approx(2 / 3)
    assert final["B"] == pytest.approx(1 / 3)
    assert res.turnover.iloc[2:].sum() == 0


def test_cannot_buy_a_stock_before_it_lists():
    p = make_prices({"A": [100.0] * 6, "B": [np.nan, np.nan, np.nan, 50, 50, 50]})
    res = run_backtest(p, weights_on(p, 0, {"A": 0.5, "B": 0.5}), cost_bps=0, slippage_bps=0)
    assert res.weights["B"].iloc[1] == 0
    assert res.exposure.iloc[1] == pytest.approx(0.5)


def test_window_starts_in_cash(prices):
    from nse_backtester.strategies import equal_weight

    res = run_backtest(prices, equal_weight(prices), start=prices.index[300])
    assert res.returns.index[0] == prices.index[300]
    assert res.gross_returns.iloc[0] == 0.0
