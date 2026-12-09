# NSE Strategy Backtester

[![CI](https://github.com/fallen-blip/nse-backtester/actions/workflows/ci.yml/badge.svg)](https://github.com/fallen-blip/nse-backtester/actions/workflows/ci.yml)
[![Backtest](https://github.com/fallen-blip/nse-backtester/actions/workflows/backtest.yml/badge.svg)](https://github.com/fallen-blip/nse-backtester/actions/workflows/backtest.yml)

A small, honest backtester for simple trading strategies on Nifty 50 stocks, 2010 to 2026. It counts
Indian trading costs, keeps tomorrow's prices out of today's decisions, checks the data before using it,
and tests every strategy out of sample with walk-forward testing.

The goal is not a strategy that "beats the market". It is a backtest whose numbers can be trusted,
including when they say a strategy doesn't work.

## What the results say

All numbers are after costs, from a real run on daily prices (full tables in
[results/summary.md](results/summary.md)).

1. **The usual benchmark is misleading here.** Holding today's 50 Nifty stocks in equal weight returned
   20.2% a year since 2010, against 10.2% for the Nifty 50 index. Most of that gap is
   **survivorship bias**: the universe is today's index members, which are by definition the companies
   that did well. The index return also leaves out dividends. So every strategy is compared with
   equal weight on the same stocks, not with the index.
2. **Nothing clearly beats that fair benchmark out of sample.** Momentum (buy last year's 10 best stocks)
   earned 19.4% a year from 2013 against 20.7% for equal weight, with more risk (Sharpe 0.69 against 0.89).
3. **Trend following trades return for safety.** The 50/200-day moving-average rule cut volatility from
   16% to 11% and the worst drawdown from -37.5% to -28.3%, but it sits in cash about a third of the time,
   so it earned about half as much.
4. **Costs decide short-term strategies.** Buying last week's biggest losers looks like the best strategy
   before costs (30.8% a year), but it turns the portfolio over 41 times a year and pays about 14% a year
   in costs. Its Sharpe ratio falls from 1.15 with no costs to 0.44 at realistic costs, and below zero at 30 bps.
5. **Fitted parameters look better than they are.** In walk-forward testing, the parameters chosen on the
   previous three years had an average Sharpe of 1.14 for momentum; on the next, unseen year they got 0.69.

### Full period (2010 to 2026), default parameters

| Strategy | CAGR | Before costs | Volatility | Sharpe | Max drawdown | Turnover / yr | Cost / yr |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nifty 50 index (buy and hold) | 10.2% | | 16.4% | 0.32 | -38.4% | | |
| Equal weight, monthly | 20.2% | 20.3% | 16.0% | 0.86 | -37.5% | 0.4x | 0.1% |
| MA crossover 50/200 | 11.4% | 11.9% | 10.8% | 0.52 | -28.3% | 1.2x | 0.4% |
| Momentum 12-1, top 10 | 23.2% | 24.6% | 19.4% | 0.88 | -42.9% | 3.2x | 1.1% |
| Mean reversion 1-week, bottom 10 | 13.6% | 30.8% | 20.2% | 0.44 | -50.2% | 41.4x | 14.1% |

### Walk-forward, out of sample only (2013 to 2026)

Each year, the parameters are chosen on the previous three years, then used unchanged on the next year.

| Strategy | CAGR | Volatility | Sharpe | Sharpe in training | Max drawdown |
|---|---:|---:|---:|---:|---:|
| Nifty 50 index (buy and hold) | 11.5% | 16.1% | 0.39 | | -38.4% |
| Equal weight, monthly | 20.7% | 16.1% | 0.89 | | -37.5% |
| MA crossover | 10.2% | 10.6% | 0.42 | 0.68 | -28.3% |
| Momentum | 19.4% | 20.4% | 0.69 | 1.14 | -42.9% |
| Mean reversion | 17.3% | 22.6% | 0.56 | 0.91 | -46.7% |

![Growth of 1 rupee, full period](results/equity.png)
![Walk-forward, out of sample](results/walkforward.png)
![Drawdowns](results/drawdowns.png)

## The strategies

| Strategy | Rule | Rebalanced |
|---|---|---|
| Equal weight | Hold every listed stock in equal weight | Monthly |
| MA crossover | Hold a stock while its 50-day average price is above its 200-day average; each gets 1/50 of the money, the rest stays in cash | Weekly |
| Momentum 12-1 | Buy the 10 stocks with the best return over the past 12 months, skipping the latest month | Monthly |
| Mean reversion | Buy the 10 stocks that fell most over the past 5 days | Weekly |

All are long-only. Walk-forward testing searches a small grid for each (for example 6 and 12 month
lookbacks, and top 5, 10 or 15 stocks for momentum; see `walkforward.py`).

## How a backtest runs

```mermaid
flowchart LR
    A[Yahoo Finance<br/>daily adjusted closes] --> B[Data checks<br/>gaps, jumps, listings]
    B --> C[Back-adjust known<br/>demergers / bad prices]
    C --> D[Strategy<br/>target weights at close t]
    D --> E[Engine<br/>trade at close t+1, pay costs]
    E --> F[Holdings drift<br/>until next rebalance]
    F --> G[Metrics, walk-forward,<br/>tables and charts]
```

Design choices that keep the numbers honest:

- **No lookahead.** A strategy decides at the close of day t using prices up to day t. The engine trades
  at the close of day t+1 (`--lag 1`), and a lag of 0 is refused. A test changes all prices after a date and
  checks that no earlier decision changes.
- **Realistic costs.** 12 bps per side for taxes and fees (securities transaction tax on delivery trades is
  0.1% on both buy and sell; exchange charges, stamp duty and GST add a little) plus 5 bps of slippage.
  The results include a table of Sharpe ratios at 0 to 50 bps.
- **Holdings drift.** Between rebalances, weights move with prices, so turnover and costs are what a real
  portfolio would pay, not a daily reset to target.
- **No buying before listing.** Stocks that listed after 2010 (for example Jio Financial, Eternal, SBI Life)
  are held only once they have prices.
- **Data checks first.** Every stock is checked for gaps, non-positive prices and one-day moves over 35%.
  Three moves turned out not to be real losses and are back-adjusted in
  [`data/adjustments.csv`](data/adjustments.csv): the Adani Enterprises demerger (June 2015), the Tata Motors
  demerger (October 2025), and a 76% one-day fall in Nestle India in January 2010 with no matching corporate
  action, treated as a data error.
- **A placebo test.** On random-walk prices with no pattern, no strategy should beat equal weight before costs.
  The test suite checks this, which catches many lookahead bugs.

### Metrics

| Metric | Meaning |
|---|---|
| CAGR | Compound annual growth rate |
| Sharpe | Average return above a 6% risk-free rate, divided by volatility, annualised |
| Sortino | Like Sharpe, but only counts downside volatility |
| Max drawdown | Largest fall from a previous peak |
| Calmar | CAGR divided by the max drawdown |
| Turnover / yr | One-way: buying 100% and later selling it all counts as 1x |
| Beta | Sensitivity to the Nifty 50 index |

## Limits

- **Survivorship bias:** the universe is the Nifty 50 as of 17 August 2026, applied back to 2010. Companies
  that left the index (or failed) are missing, which flatters every strategy. Comparing with equal weight on
  the same stocks removes much of this from the comparison, but not all of it, because momentum leans
  towards the stocks that went on to succeed.
- **Data:** daily closes from Yahoo Finance through `yfinance`, adjusted for splits and dividends by Yahoo.
  Yahoo's data is for personal use, so no prices are stored in this repo; the code downloads them.
- **Prices:** closing prices only, so trades are assumed to fill at the close. No intraday data.
- **Cash earns nothing,** which understates the MA crossover strategy (it is often in cash).
- **Benchmark:** the Nifty 50 price index excludes dividends (roughly 1 to 1.5% a year).
- **Many tries:** four strategies and a parameter grid were tested. The best of many backtests looks better
  than its real chance of working, which is another reason to trust the walk-forward numbers over the full period.
- **Not included:** taxes on gains, shorting, position limits, market impact beyond a fixed slippage.

## What I'd do next

1. Use point-in-time index membership (from NSE's index change notices) to remove survivorship bias.
2. Cross-check prices against NSE's daily bhavcopy files.
3. Add confidence intervals (bootstrap) and a deflated Sharpe ratio for the number of strategies tried.
4. Let cash earn the T-bill rate, and try volatility targeting and a trend filter on momentum.

## Run it

```bash
pip install -e ".[data,dev]"
nse-bt run                 # downloads prices (cached in data/cache/), writes results/
nse-bt run --synthetic     # random-walk prices, no download
nse-bt run --cost-bps 20 --slippage-bps 10 --start 2015-01-01
pytest -q
```

On GitHub, the **Backtest** workflow runs `nse-bt run` on real data whenever the code changes and commits the
new `results/`. The **CI** workflow runs lint, the tests and a synthetic run.

## Layout

```text
src/nse_backtester/
  data.py         download and cache prices; synthetic prices for tests
  quality.py      data checks and back-adjustments
  strategies.py   strategies -> target weights
  engine.py       day-by-day simulation: lag, drift, costs
  metrics.py      CAGR, Sharpe, Sortino, drawdown, beta, turnover
  walkforward.py  choose parameters on the past, test on the next year
  report.py       markdown tables and charts
  cli.py          the nse-bt command
tests/            31 tests: lookahead, costs, drift, metrics, walk-forward, data checks, placebo
data/             Nifty 50 universe and known adjustments (no prices)
results/          generated tables, charts and metrics.json
```

## Licence

Code: MIT. Price data comes from Yahoo Finance via the open-source `yfinance` package, which is not
affiliated with Yahoo; check Yahoo's terms before using the data. This is a learning project, not
investment advice.
