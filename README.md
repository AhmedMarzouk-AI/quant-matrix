# quant-matrix: cross-sectional factors on 49 US industries, tested out of sample

A small research engine that builds a factor matrix from trailing returns only,
forms long/short portfolios from it, charges for the trading, and reports what
survives. No backtest library, no parameter search: three factors chosen before
the run, one protocol, and the numbers below are the whole result.

**Headline:** industry momentum earns **5.7% a year net** of 10 bp costs over
1970-2026, Sharpe **0.43**, Newey-West t-stat **3.17**. One-month reversal
*loses* **10.9% a year**, and the reason is in its turnover column: **3.0** per
month, against 0.87 for momentum. An equal-weight blend of the three factors
returns **-2.9%**, which is what a blend deserves when one of its inputs is a
cost sink.

| Factor, 1970-2026 | Ann. return (net) | Vol | Sharpe | NW t | Max DD | Turnover/mo |
|---|---|---|---|---|---|---|
| Momentum 12-1 | **+5.74%** | 16.2% | **0.43** | **+3.17** | -55.5% | 0.87 |
| Reversal 1m | -10.86% | 13.1% | -0.81 | -6.12 | -99.9% | 3.01 |
| Low volatility 36m | -2.74% | 15.6% | -0.10 | -0.68 | -92.5% | 0.22 |
| Equal-weight composite | -2.88% | 13.6% | -0.15 | -1.04 | -90.5% | 2.11 |
| Equal-weight universe (long only) | +11.24% | 17.2% | 0.71 | +5.31 | -52.6% | - |

## The question

If a factor is real, it should survive three things: it must be computable from
data that existed at the time, it must still pay after the trading it demands,
and it must not depend on one lucky decade. This repo applies all three to
factors that are old enough to be uninteresting, on a universe chosen so that
survivorship bias cannot flatter them.

## The data

Ken French Data Library, **49 Industry Portfolios**, value-weighted monthly
returns, **1926-07 to 2026-10**, 1,204 months, 49 industries, 4.9% of cells
missing (an industry with no listed firm that month).

Industry portfolios rather than a hand-picked stock list, for one reason:
they are reconstructed every year from all listed firms, so a company that went
to zero is in the history instead of quietly missing from it. Any result here is
weaker than the same result on single stocks, and it is not inflated by
survivors.

## Protocol

* **Timing.** A score used to trade month *t* is built from returns up to
  month *t-1*. `tests/test_quant_matrix.py` proves it: the panel computed on a
  truncated history equals the panel computed on the full one at the cutoff
  month, and mutating month *t*'s return does not move month *t*'s score.
* **Portfolio.** Long the top 10 industries by score, short the bottom 10, equal
  weight, rebalanced monthly. 10 long and 10 short of 49 is roughly a quintile
  each side.
* **Costs.** `cost = sum(|w_t - w_{t-1}|) * 10bp`, charged every month. A
  complete replacement of both legs costs 40 bp.
* **Statistics.** Newey-West t-statistic with 6 lags, because monthly factor
  returns are autocorrelated and a plain t overstates the evidence. Geometric
  annualised returns, drawdown on the compounded net series.

## The factor matrix

Four columns, one per month, 49 rows, all z-scored across industries:

| Factor | Definition |
|---|---|
| `momentum_12_1` | 11-month return from *t-12* to *t-2*. The two-month lag skips the recent month, which is the part that reverses. |
| `reversal_1m` | Negative of the month *t-1* return. |
| `low_vol_36m` | Negative 36-month volatility through *t-1*. |
| `composite` | Mean of the three z-scores, re-standardised. |

The last month's panel is written to
[`results/factor_panel_last_month.csv`](results/factor_panel_last_month.csv)
so the matrix can be inspected without re-running anything.

## What the numbers say

**Momentum is the one factor that survives.** 5.7% a year net since 1970 with a
t-stat of 3.17; 5.4% with a t of 4.13 over the full century; 4.1% with a t of
1.96 since 1990. That last line is the honest one: the effect is roughly halving
per twenty years, and the post-1990 t-stat is not significant at the 5% level.
This reproduces the direction of the published industry-momentum result
(Moskowitz and Grinblatt, 1999) and reproduces its decay too.

**Reversal is negative even before costs.** Gross return -7.6% a year. This is
not a cost problem that better execution would fix: at the industry level the
last month's return keeps going, so shorting it is the wrong sign. The turnover
of 3.0 per month makes it worse, and the -99.9% drawdown is what compounding a
negative monthly mean for 57 years looks like.

**Low volatility does not work as a long/short here.** -2.7% a year, t of -0.68,
so it is indistinguishable from zero, and it earns nothing for the 0.22 monthly
turnover it costs. On a long-only basis the low-volatility story is a different
one; this is the long/short version and it does not pay.

**The composite is the cautionary tale.** Averaging three z-scores gives the
reversal factor an equal vote, and reversal is a cost sink, so the blend returns
-2.9% with turnover above 2.0. An equal-weight composite is a design choice, not
a neutral one, and here it is the wrong choice. It is reported rather than
quietly replaced with the best single factor, because that replacement is how a
backtest becomes a story.

**Long only, it is still behind the universe.** The top quintile of the
composite earns 8.95% a year net since 1970 with a Sharpe of 0.61 and a -51.7%
drawdown, against 11.24% and 0.71 for holding all 49 industries equally. The
factor tilts the portfolio away from the industries that did best, and the
diversification is not worth the tilt.

## Use it

```bash
pip install numpy pandas matplotlib

python scripts/download_data.py    # Ken French 49 industries -> data/
python scripts/run_study.py        # -> results/metrics.json + 2 figures
python -m unittest discover -s tests -v
```

```python
from quant_matrix import load_industry_returns, build_factor_panel, run_factor_backtest

returns = load_industry_returns("data/49_Industry_Portfolios.csv")
panel = build_factor_panel(returns)
bt = run_factor_backtest(returns, panel["momentum_12_1"], n_long=10, n_short=10,
                         cost_bps=10.0, start="1970-01")
print(bt["sharpe_net"], bt["nw_t_stat"])
```

## Reproducing

Python 3.10, numpy 2.2.6, pandas 2.3.3, matplotlib 3.10.9, one core. The full
study runs in **7 seconds**. Every number in this README is written by
`scripts/run_study.py` into `results/metrics.json`; none is typed by hand.

## Limits

* **Industry portfolios dampen factor spreads.** 49 diversified portfolios
  cannot show the dispersion 49 stocks would. A weak result here is not proof
  the factor is dead in single names, and a strong one is not proof it is
  tradeable in them.
* **Value-weighted returns only.** Equal-weighted industry returns are in the
  same source file and are not used; the equal-weighted version loads on small
  firms and would need a liquidity model to be believable.
* **No borrow cost, no shorting constraints, no market impact.** 10 bp per unit
  of turnover is a cost model, not an execution model. A short leg in an
  industry with a hard-to-borrow basket would cost more.
* **Monthly close-to-close.** No intraday execution, no slippage between the
  signal and the fill.
* **One universe, three factors, no search.** That is deliberate: a search over
  factor definitions on the same 1,204 months would produce a better-looking
  number and a worse result. It also means the negative findings are about
  *these* definitions, not about the factors in general.
* **French data revisions.** The library restates history when CRSP revises, so
  a rerun next year will not match this file to the basis point.
