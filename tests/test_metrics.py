import numpy as np
import pandas as pd
import pytest

from nse_backtester import metrics


def test_max_drawdown_of_known_path():
    # 100 -> 120 -> 90 -> 130: worst fall is 120 -> 90 = -25%.
    r = pd.Series([0.2, 90 / 120 - 1, 130 / 90 - 1])
    assert metrics.max_drawdown(r) == pytest.approx(-0.25)


def test_cagr_of_doubling_over_one_year():
    r = pd.Series([2 ** (1 / 252) - 1] * 252)
    assert metrics.cagr(r) == pytest.approx(1.0)


def test_sharpe_is_zero_when_earning_the_risk_free_rate_on_average(rng):
    rf_daily = 1.06 ** (1 / 252) - 1
    noise = rng.normal(0, 0.01, 1000)
    r = pd.Series(rf_daily + noise - noise.mean())
    assert metrics.sharpe(r, rf=0.06) == pytest.approx(0.0, abs=1e-12)


def test_sortino_ignores_upside_volatility():
    calm = pd.Series([0.001, -0.001] * 200)
    spiky_up = pd.Series([0.001, -0.001] * 199 + [0.05, -0.001])
    assert metrics.sortino(spiky_up, rf=0) > metrics.sortino(calm, rf=0)


def test_beta_of_twice_leveraged_series(rng):
    b = pd.Series(rng.normal(0, 0.01, 500))
    assert metrics.beta(2 * b, b) == pytest.approx(2.0)


def test_summary_turnover_is_one_way():
    r = pd.Series(np.zeros(252))
    t = pd.Series(np.zeros(252))
    t.iloc[0] = 1.0  # buy 100%
    t.iloc[-1] = 1.0  # sell 100%
    s = metrics.summary(r, turnover=t)
    assert s["Turnover / yr"] == pytest.approx(1.0)
