import numpy as np
import pandas as pd

from nse_backtester.quality import check_prices, clean_prices
from nse_backtester.walkforward import walk_forward


def test_walk_forward_only_tests_on_years_after_training(prices):
    wf = walk_forward(prices, "momentum", grid={"lookback": [63, 126], "top_n": [3]}, train_years=1)
    for _, fold in wf.folds.iterrows():
        last_train_year = int(fold["train"].split("-")[1])
        assert last_train_year < fold["test_year"]
    years = sorted(set(wf.returns.index.year))
    assert years == list(wf.folds["test_year"])
    assert not wf.returns.index.duplicated().any()


def test_quality_flags_unadjusted_split():
    idx = pd.bdate_range("2024-01-01", periods=6)
    p = pd.DataFrame({"OK": [100, 101, 102, 101, 103, 104], "SPLIT": [200, 202, 101, 100, 102, 103]}, index=idx)
    report = check_prices(p)
    assert report.loc["SPLIT", "big_jumps"] == 1
    assert report.loc["OK", "big_jumps"] == 0


def test_clean_fills_short_gaps_but_not_before_listing():
    idx = pd.bdate_range("2024-01-01", periods=6)
    p = pd.DataFrame({"A": [np.nan, np.nan, 10, np.nan, 11, 0.0]}, index=idx)
    c = clean_prices(p)["A"]
    assert c.iloc[:2].isna().all()
    assert c.iloc[3] == 10
    assert c.iloc[5] == 11  # zero price treated as missing, then filled


def test_big_moves_lists_each_jump_with_its_date():
    from nse_backtester.quality import big_moves

    idx = pd.bdate_range("2024-01-01", periods=6)
    p = pd.DataFrame({"OK": [100, 101, 102, 101, 103, 104], "SPLIT": [200, 202, 101, 100, 102, 103]}, index=idx)
    moves = big_moves(p)
    assert list(moves["ticker"]) == ["SPLIT"]
    assert moves.loc[0, "date"] == idx[2].date()
    assert round(moves.loc[0, "move"], 2) == -0.5


def test_adjustment_removes_a_demerger_drop_without_touching_later_prices():
    from nse_backtester.quality import apply_adjustments

    idx = pd.bdate_range("2024-01-01", periods=5)
    p = pd.DataFrame({"A": [100.0, 102.0, 61.2, 62.0, 63.0]}, index=idx)
    adj = pd.DataFrame({"ticker": ["A"], "date": [idx[2]], "reason": ["demerger"]})
    out = apply_adjustments(p, adj)["A"]
    assert abs(out.pct_change().iloc[2]) < 1e-12
    assert list(out.iloc[2:]) == [61.2, 62.0, 63.0]
    assert abs(out.iloc[1] / out.iloc[0] - 1.02) < 1e-12
