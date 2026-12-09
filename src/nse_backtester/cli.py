"""Command line: ``nse-bt run`` fetches data, runs every strategy, and writes results/."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import pandas as pd

from . import data, quality, report
from .engine import buy_and_hold, run_backtest
from .metrics import cagr, sharpe, summary
from .strategies import STRATEGIES
from .walkforward import walk_forward

LABELS = {
    "nifty50_index": "Nifty 50 index (buy and hold)",
    "equal_weight": "Equal weight, monthly",
    "ma_crossover": "MA crossover 50/200",
    "momentum": "Momentum 12-1, top 10",
    "mean_reversion": "Mean reversion 1-week, bottom 10",
}


def _load(args) -> tuple[pd.DataFrame, pd.Series | None, pd.DataFrame]:
    if args.synthetic:
        prices = data.synthetic_prices(start=args.fetch_start)
        return prices, None, quality.check_prices(prices)
    tickers = data.load_universe(args.universe)
    raw = data.fetch_prices([*tickers, data.BENCHMARK], start=args.fetch_start, end=args.end, cache_dir=args.cache)
    bench = raw.pop(data.BENCHMARK) if data.BENCHMARK in raw else None
    checks = quality.check_prices(raw)
    return raw, bench, checks


def cmd_run(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw, bench_px, checks = _load(args)
    adjustments = pd.DataFrame(columns=["ticker", "date", "reason"])
    if not args.synthetic and args.adjustments and Path(args.adjustments).exists():
        adjustments = pd.read_csv(args.adjustments)
    prices = quality.clean_prices(quality.apply_adjustments(raw, adjustments))
    start = pd.Timestamp(args.start)
    end = prices.index.max()
    engine = {"cost_bps": args.cost_bps, "slippage_bps": args.slippage_bps, "lag": args.lag}

    bench = buy_and_hold(bench_px, start=start) if bench_px is not None else None
    rows, curves, gross = {}, {}, {}
    if bench is not None:
        rows["nifty50_index"] = summary(bench, args.rf)
        curves["nifty50_index"] = bench
    for name, fn in STRATEGIES.items():
        res = run_backtest(prices, fn(prices), start=start, **engine)
        rows[name] = summary(res.returns, args.rf, res.turnover, res.costs, res.exposure, bench)
        rows[name]["Gross CAGR"] = cagr(res.gross_returns)
        curves[name] = res.returns
        gross[name] = res

    full = pd.DataFrame(rows).T.rename(index=LABELS)
    cols = [
        "CAGR",
        "Gross CAGR",
        "Volatility",
        "Sharpe",
        "Sortino",
        "Max drawdown",
        "Calmar",
        "Turnover / yr",
        "Cost drag / yr",
        "Avg invested",
        "Beta",
    ]
    full = full[[c for c in cols if c in full.columns]]

    # Walk-forward, out of sample.
    first_test = start.year + args.train_years
    wf_rows, wf_curves, folds_md = {}, {}, []
    oos_start = pd.Timestamp(first_test, 1, 1)
    if bench is not None:
        b = bench.loc[bench.index >= oos_start]
        wf_rows["nifty50_index"] = summary(b, args.rf)
        wf_curves["nifty50_index"] = b
    ew = curves["equal_weight"].loc[curves["equal_weight"].index >= oos_start]
    wf_rows["equal_weight"] = summary(ew, args.rf)
    wf_curves["equal_weight"] = ew
    wf_prices = prices.loc[prices.index >= start - pd.DateOffset(years=2)]
    for name in ["ma_crossover", "momentum", "mean_reversion"]:
        wf = walk_forward(
            wf_prices, name, train_years=args.train_years, first_test_year=first_test, rf=args.rf, **engine
        )
        wf_rows[name] = summary(wf.returns, args.rf, wf.turnover, wf.costs, wf.exposure, bench)
        wf_curves[name] = wf.returns
        folds = wf.folds.set_index("test_year")
        folds_md.append(f"#### {LABELS[name]}\n\n" + report.to_markdown(folds, "Test year"))
        wf_rows[name]["Avg train Sharpe"] = float(folds["train_sharpe"].mean())
    wf_table = pd.DataFrame(wf_rows).T.rename(index=LABELS)
    wf_cols = [
        "CAGR",
        "Volatility",
        "Sharpe",
        "Avg train Sharpe",
        "Max drawdown",
        "Turnover / yr",
        "Cost drag / yr",
        "Avg invested",
    ]
    wf_table = wf_table[[c for c in wf_cols if c in wf_table.columns]]

    # How much do costs matter?
    sens = {}
    for name in ["ma_crossover", "momentum", "mean_reversion"]:
        w = STRATEGIES[name](prices)
        sens[LABELS[name]] = {
            f"{c} bps": sharpe(
                run_backtest(prices, w, start=start, cost_bps=c, slippage_bps=0, lag=args.lag).returns, args.rf
            )
            for c in [0, 10, 17, 30, 50]
        }
    sens_table = pd.DataFrame(sens).T

    # Charts.
    named = {LABELS[k]: v for k, v in curves.items()}
    report.plot_equity(named, out / "equity.png", f"Full period, after costs ({start.year} to {end.year})")
    report.plot_drawdowns(named, out / "drawdowns.png", "Drawdowns, after costs")
    report.plot_equity(
        {LABELS[k]: v for k, v in wf_curves.items()},
        out / "walkforward.png",
        f"Walk-forward, out of sample only ({first_test} to {end.year})",
    )

    moves = quality.big_moves(raw)
    gaps = checks[checks["missing_after_listing"] > 5]
    late = checks[pd.to_datetime(checks["first_date"]) > start]
    md = [
        f"# Results\n\nGenerated by `nse-bt run` on {date.today().isoformat()}.",
        f"Data: {'synthetic random walks' if args.synthetic else 'Yahoo Finance via yfinance, adjusted closes'}, "
        f"{len(prices.columns)} stocks, evaluated {start.date()} to {end.date()}. "
        f"Costs {args.cost_bps:g} bps + slippage {args.slippage_bps:g} bps per side, trades {args.lag} day "
        f"after the signal, risk-free rate {args.rf:.0%} a year.",
        "## Full period, default parameters\n\n" + report.to_markdown(full, "Strategy"),
        f"## Walk-forward, out of sample ({first_test} onwards)\n\n"
        f"Parameters are re-chosen each year on the previous {args.train_years} years, then tested on the "
        "next year only.\n\n" + report.to_markdown(wf_table, "Strategy"),
        "### Chosen parameters by year\n\n" + "\n\n".join(folds_md),
        "## Sharpe ratio at different trading costs (per side, full period)\n\n"
        + report.to_markdown(sens_table, "Strategy"),
        "## Data checks\n\n"
        f"- Stocks that listed after the start date (held only once they have prices): "
        f"{', '.join(f'{t} ({d})' for t, d in late['first_date'].items()) or 'none'}\n"
        f"- Stocks missing more than 5 days after listing: {', '.join(gaps.index) or 'none'}\n"
        "- One-day moves over 35%, to check against corporate actions (splits, demergers) or real news:\n\n"
        + (report.to_markdown(moves.set_index("ticker"), "Ticker") if len(moves) else "none")
        + "\n\nAdjusted before the backtest (from `data/adjustments.csv`):\n\n"
        + (report.to_markdown(adjustments.set_index("ticker"), "Ticker") if len(adjustments) else "none")
        + "\n\n<details><summary>Coverage by stock</summary>\n\n"
        + report.to_markdown(checks, "Ticker")
        + "\n\n</details>",
    ]
    (out / "summary.md").write_text("\n\n".join(md) + "\n")
    meta = {
        "run_date": date.today().isoformat(),
        "start": str(start.date()),
        "end": str(end.date()),
        "stocks": list(prices.columns),
        "settings": {k: v for k, v in vars(args).items() if k != "func"},
        "full_period": json.loads(full.to_json(orient="index")),
        "walk_forward": json.loads(wf_table.to_json(orient="index")),
    }
    (out / "metrics.json").write_text(json.dumps(meta, indent=2))
    print(report.to_markdown(full, "Strategy"))
    print()
    print(report.to_markdown(wf_table, "Strategy"))
    print(f"\nWrote {out / 'summary.md'} and charts.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="nse-bt", description="Backtest simple strategies on Nifty 50 stocks.")
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="fetch data, run all strategies and walk-forward, write results/")
    run.add_argument("--universe", default="data/nifty50_universe.csv")
    run.add_argument("--fetch-start", default="2008-01-01", help="first date to download (extra years warm up signals)")
    run.add_argument("--start", default="2010-01-01", help="first date of the evaluated period")
    run.add_argument("--end", default=None)
    run.add_argument("--cost-bps", type=float, default=12.0, help="taxes and fees per side, in basis points")
    run.add_argument("--slippage-bps", type=float, default=5.0, help="price impact per side, in basis points")
    run.add_argument("--lag", type=int, default=1, help="trading days between signal and trade")
    run.add_argument("--rf", type=float, default=0.06, help="annual risk-free rate for Sharpe and Sortino")
    run.add_argument("--train-years", type=int, default=3)
    run.add_argument("--cache", default="data/cache")
    run.add_argument("--adjustments", default="data/adjustments.csv", help="known jumps to back-adjust")
    run.add_argument("--out", default="results")
    run.add_argument("--synthetic", action="store_true", help="use random-walk prices instead of downloading")
    run.set_defaults(func=cmd_run)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
