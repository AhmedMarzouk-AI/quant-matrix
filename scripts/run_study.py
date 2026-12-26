#!/usr/bin/env python3
"""The experiment: three cross-sectional factors on 49 US industry portfolios.

Everything is walk-forward by construction: a score used to trade month t is
built from returns up to month t-1. Costs are charged on the change in weights.
Writes results/metrics.json and two figures.
"""

from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_matrix.backtest import equal_weight_benchmark, run_factor_backtest
from quant_matrix.data import load_industry_returns
from quant_matrix.factors import build_factor_panel

COST_BPS = 10.0
N_LONG = N_SHORT = 10  # quintiles of 49 industries
WINDOWS = {"1927-2026": (None, None), "1970-2026": ("1970-01", None), "1990-2026": ("1990-01", None)}


def main() -> int:
    returns = load_industry_returns(ROOT / "data" / "49_Industry_Portfolios.csv")
    panel = build_factor_panel(returns)

    results = {}
    for factor_name, scores in panel.items():
        per_window = {}
        for label, (start, end) in WINDOWS.items():
            bt = run_factor_backtest(
                returns, scores, n_long=N_LONG, n_short=N_SHORT, cost_bps=COST_BPS,
                start=start, end=end,
            )
            per_window[label] = {
                k: (round(v, 4) if isinstance(v, float) else v)
                for k, v in bt.items()
                if k not in {"gross_series", "net_series", "holdings_last"}
            }
        results[factor_name] = per_window

    benchmark = {}
    for label, (start, end) in WINDOWS.items():
        b = equal_weight_benchmark(returns, start=start, end=end)
        benchmark[label] = {k: (round(v, 4) if isinstance(v, float) else v)
                            for k, v in b.items() if k != "series"}

    # Long-only decile of the composite, for the person who cannot short.
    composite = panel["composite"]
    long_only = run_factor_backtest(
        returns, composite, n_long=N_LONG, n_short=0, cost_bps=COST_BPS, start="1970-01"
    )

    # Series for the figure and for anyone who wants to redo the statistics.
    series = {}
    for name in ["composite", "momentum_12_1", "reversal_1m", "low_vol_36m"]:
        bt = run_factor_backtest(returns, panel[name], n_long=N_LONG, n_short=N_SHORT,
                                 cost_bps=COST_BPS, start="1970-01")
        series[name] = bt["net_series"]
    bench_series = equal_weight_benchmark(returns, start="1970-01")["series"]

    summary = {
        "data": {
            "source": "Ken French Data Library, 49 Industry Portfolios, value-weighted monthly returns",
            "first_month": str(returns.index.min()),
            "last_month": str(returns.index.max()),
            "n_months": int(len(returns)),
            "n_industries": int(returns.shape[1]),
            "missing_share": round(float(returns.isna().mean().mean()), 4),
        },
        "protocol": {
            "long_short": f"top {N_LONG} long, bottom {N_SHORT} short, equal weight, monthly rebalance",
            "cost_bps_one_way": COST_BPS,
            "cost_model": "cost = sum(|w_t - w_{t-1}|) * cost_bps / 1e4, charged monthly",
            "timing": "score at month t uses returns up to t-1; return earned in month t",
            "factors": {
                "momentum_12_1": "11-month return t-12..t-2, cross-sectional z-score",
                "reversal_1m": "negative of month t-1 return, cross-sectional z-score",
                "low_vol_36m": "negative 36-month volatility through t-1, cross-sectional z-score",
                "composite": "mean of the three z-scores, re-standardised",
            },
        },
        "factors": results,
        "benchmark_equal_weight": benchmark,
        "composite_long_only": {k: (round(v, 4) if isinstance(v, float) else v)
                                for k, v in long_only.items()
                                if k not in {"gross_series", "net_series", "holdings_last"}},
    }

    # The factor matrix itself, for the most recent month, so the panel is
    # inspectable without re-running the study.
    last = panel["composite"].dropna(how="all").index[-1]
    snapshot = pd.DataFrame({name: panel[name].loc[last] for name in panel}).round(4)
    snapshot.index.name = f"industries_at_{last}"
    snapshot.to_csv(ROOT / "results" / "factor_panel_last_month.csv")

    out = ROOT / "results" / "metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))

    # Figure 1: what survived and what did not, on the same start date.
    def to_dt(series):
        idx = pd.PeriodIndex(series.index, freq="M").to_timestamp()
        return pd.Series(series.values, index=idx)

    mom = to_dt(series["momentum_12_1"])
    comp = to_dt(series["composite"])
    bench = to_dt(bench_series)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ax = axes[0]
    (1 + mom).cumprod().plot(ax=ax, label="momentum 12-1 long-short (net)", lw=1.6)
    (1 + bench).cumprod().plot(ax=ax, label="equal-weight universe (long only)", lw=1.2, color="grey")
    ax.set_yscale("log")
    ax.set_ylabel("growth of 1 (log scale)")
    ax.set_title("Momentum, 10 long / 10 short, 10 bp costs")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    (1 + comp).cumprod().plot(ax=ax, label="equal-weight composite (net)", lw=1.6, color="#b0413e")
    ax.axhline(1.0, color="black", lw=0.8, ls=":")
    ax.set_ylabel("growth of 1")
    ax.set_title("Composite: an equal vote for a cost sink")
    ax.legend(frameon=False, fontsize=8)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelrotation=0)
    fig.suptitle("49 US industry portfolios, 1970-2026, net of 10 bp per unit of turnover", fontsize=10)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "factor_curves.png", dpi=160)
    plt.close(fig)

    # Figure 2: Sharpe by factor and window.
    labels = list(WINDOWS)
    factors = ["momentum_12_1", "reversal_1m", "low_vol_36m", "composite"]
    x = np.arange(len(factors))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, label in enumerate(labels):
        vals = [results[f][label]["sharpe_net"] for f in factors]
        ax.bar(x + (i - 1) * width, vals, width, label=label)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f.replace("_", " ") for f in factors])
    ax.set_ylabel("net Sharpe")
    ax.set_title("Net Sharpe by factor and sample")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "sharpe_by_factor.png", dpi=160)
    plt.close(fig)

    for f in factors:
        row = results[f]["1970-2026"]
        print(f"{f:16s} 1970-2026: ret {row['ann_return_net']:+.3f}  vol {row['ann_vol']:.3f} "
              f"sharpe {row['sharpe_net']:+.2f}  t {row['nw_t_stat']:+.2f}  "
              f"dd {row['max_drawdown_net']:+.3f}  turnover {row['avg_turnover']:.3f}")
    b = benchmark["1970-2026"]
    print(f"{'benchmark':16s} 1970-2026: ret {b['ann_return']:+.3f}  vol {b['ann_vol']:.3f} "
          f"sharpe {b['sharpe']:+.2f}  dd {b['max_drawdown']:+.3f}")
    print("long-only composite:", {k: long_only[k] for k in
          ["ann_return_net", "ann_vol", "sharpe_net", "max_drawdown_net", "nw_t_stat"]})
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
