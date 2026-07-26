# Adaptive Market Regime Detection using HMM

Detects hidden market regimes (bull/bear/crisis/high-growth) using a Gaussian
HMM, then switches portfolio allocation across Equity/Gold/Bond based on the
detected regime. Backtested with expanding walk-forward validation so the
model never sees future data.

## Data

Pulled from Yahoo Finance (`yfinance`), 2014-01-01 to 2026-06-30:

- Equity → NIFTYBEES.NS
- Gold → GOLDBEES.NS
- Bond → LIQUIDBEES.NS
- VIX → ^INDIAVIX

Used LIQUIDBEES instead of ^TNX because ^TNX is a yield, not a price —
`pct_change()` on it gives fake 100%+ "returns" when the yield moves from
like 0.32 to 0.65. LIQUIDBEES is an actual tradeable low-risk ETF.

## Why 4 regimes

Ran BIC on 2/3/4 states using only the first 5 years of data:

| States | BIC |
|---|---|
| 2 | 20670.86 |
| 3 | 19214.88 |
| 4 | 18342.89 |

4 wins. Didn't test 5+ states — BIC was still dropping at 4, so worth
checking higher counts if you extend this.

## Why these features

Returns, 20-day rolling volatility, 20-day momentum, 20-day MA ratio, and
rolling correlation (equity-gold, equity-bond). Basically trying to capture
level, spread, direction, and co-movement — plain price data alone doesn't
give the HMM anything to cluster on.

## Data cleaning

Missing values, duplicates, and invalid (≤0) prices get checked and repaired
before feature engineering. Also clip daily returns >20% and a few
feature-specific sanity limits, to stop one bad data point from wrecking the
model or the backtest P&L.

One thing to flag honestly: the cleaning/interpolation and clipping happen
once on the full dataset, not separately inside each walk-forward window.
It's a minor form of look-ahead (a missing value could theoretically get
filled using a later price) but it only touches a handful of glitchy/missing
points — the actual regime detection and portfolio weights are 100% re-fit
per window with no future data involved.

## No look-ahead in the actual backtest

Phases 4.1-4.14 do one exploratory run (5y train / rest test) just to pick
`best_states` and sanity-check the code — that part isn't the real result.

The real test is the walk-forward loop: every window re-fits its own scaler,
HMM, and portfolio weights only on that window's training data, then trades
the next year out-of-sample. Transaction costs charged on every rebalance.

## Results

10 bps transaction cost per unit turnover, walk-forward test period:

| Strategy | CAGR | Ann. Return | Ann. Vol | Sharpe | Sortino | Max DD | Calmar |
|---|---|---|---|---|---|---|---|
| Dynamic | 7.74% | 7.65% | 5.86% | 1.31 | 1.38 | -10.22% | 0.76 |
| Dynamic (no cost) | 8.30% | 8.17% | 5.86% | 1.39 | 1.47 | -10.02% | 0.83 |
| Equal Weight | 12.63% | 12.50% | 10.59% | 1.18 | 1.28 | -15.13% | 0.83 |
| Static 60/40 | 12.55% | 12.73% | 13.15% | 0.97 | 1.07 | -24.07% | 0.52 |

Lower return than the static benchmarks, but roughly half the volatility and
drawdown, and best Sharpe of the group. Trading return for safety — not free
alpha.

Regimes detected overall:

| Regime | Label | Avg Daily Return | Vol | % of days |
|---|---|---|---|---|
| 0 | Crisis | 0.014% | 1.63% | 29.1% |
| 1 | Bear | 0.026% | 0.73% | 40.0% |
| 2 | Bull | 0.122% | 0.55% | 26.2% |
| 3 | High Growth | 0.134% | 0.94% | 4.7% |

## Running it

```bash
pip install yfinance hmmlearn pyportfolioopt scikit-learn pandas numpy matplotlib scipy
jupyter notebook final_soq_project.ipynb
```

Just run all cells top to bottom. Needs internet for the Yahoo Finance pull,
no local data files needed.

## Reproducing results

`RANDOM_STATE = 42` everywhere the HMM trains, so regimes come out the same
given the same data. Yahoo can occasionally revise historical prices though,
so don't expect bit-for-bit identical numbers forever. Main knobs to tweak
are in the config cells: `START_DATE`, `END_DATE`, `INITIAL_TRAIN_YEARS` (5),
`TEST_YEARS` (1), `TRANSACTION_COST` (0.001), `INITIAL_CAPITAL` (100000).

## Known limitations

- Number of HMM states is picked once and reused for every window instead of
  being re-checked as more data comes in.
- BIC search capped at 4 states — didn't confirm it turns upward after that.
- Global cleaning/clipping instead of per-window (see above).
