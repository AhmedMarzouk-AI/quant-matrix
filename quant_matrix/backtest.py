"""Portfolio formation, costs and the statistics that keep the result honest."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sharpe(monthly_returns: np.ndarray, periods: int = 12) -> float:
    r = np.asarray(monthly_returns, dtype=float)
    if r.size < 2 or r.std(ddof=1) == 0:
        return 0.0
    return float(r.mean() / r.std(ddof=1) * np.sqrt(periods))


def max_drawdown(monthly_returns: np.ndarray) -> float:
    r = np.asarray(monthly_returns, dtype=float)
    equity = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(equity)
    return float((equity / peak - 1.0).min())


def newey_west_t(monthly_returns: np.ndarray, lag: int = 6) -> float:
    """t-statistic of the mean with Newey-West standard errors.

    Monthly factor returns are autocorrelated and heteroskedastic; a plain t
    overstates the evidence, so this is the number quoted everywhere below.
    """
    r = np.asarray(monthly_returns, dtype=float)
    n = r.size
    if n < lag + 2:
        return 0.0
    mu = r.mean()
    demeaned = r - mu
    gamma0 = float((demeaned ** 2).mean())
    var = gamma0
    for l in range(1, lag + 1):
        weight = 1.0 - l / (lag + 1.0)
        gamma = float((demeaned[l:] * demeaned[:-l]).mean())
        var += 2.0 * weight * gamma
    se = np.sqrt(var / n)
    return float(mu / se) if se > 0 else 0.0


def form_weights(scores: pd.Series, n_long: int, n_short: int) -> pd.Series:
    """Equal-weight long the top scores, short the bottom, zero everywhere else."""
    clean = scores.dropna()
    if len(clean) < max(1, n_long + n_short):
        return pd.Series(0.0, index=scores.index)
    ranked = clean.sort_values()
    w = pd.Series(0.0, index=scores.index)
    if n_long:
        w[ranked.index[-n_long:]] = 1.0 / n_long
    if n_short:
        w[ranked.index[:n_short]] = -1.0 / n_short
    return w


def run_factor_backtest(
    returns: pd.DataFrame,
    scores: pd.DataFrame,
    n_long: int = 10,
    n_short: int = 10,
    cost_bps: float = 10.0,
    start: str | None = None,
    end: str | None = None,
) -> dict:
    """Walk the panel month by month. `scores` at month t must use data up to t-1."""
    months = [m for m in scores.index if m in returns.index]
    if start:
        months = [m for m in months if str(m) >= start]
    if end:
        months = [m for m in months if str(m) <= end]

    gross, net, turnovers, prev_w = [], [], [], None
    holdings = []
    for month in months:
        w = form_weights(scores.loc[month], n_long, n_short)
        r = returns.loc[month].reindex(w.index).fillna(0.0)
        gross_r = float((w * r).sum())
        turnover = 0.0 if prev_w is None else float((w - prev_w).abs().sum())
        cost = turnover * cost_bps / 1e4
        gross.append(gross_r)
        net.append(gross_r - cost)
        turnovers.append(turnover)
        prev_w = w
        holdings.append(w[w != 0].index.tolist())

    gross = np.array(gross)
    net = np.array(net)
    return {
        "n_months": len(months),
        "first_month": str(months[0]) if months else None,
        "last_month": str(months[-1]) if months else None,
        "ann_return_gross": float((1 + gross).prod() ** (12 / len(gross)) - 1) if len(gross) else 0.0,
        "ann_return_net": float((1 + net).prod() ** (12 / len(net)) - 1) if len(net) else 0.0,
        "ann_vol": float(net.std(ddof=1) * np.sqrt(12)) if len(net) > 1 else 0.0,
        "sharpe_net": sharpe(net),
        "max_drawdown_net": max_drawdown(net),
        "hit_rate": float((net > 0).mean()) if len(net) else 0.0,
        "avg_turnover": float(np.mean(turnovers[1:])) if len(turnovers) > 1 else 0.0,
        "nw_t_stat": newey_west_t(net),
        "monthly_mean": float(net.mean()) if len(net) else 0.0,
        "gross_series": pd.Series(gross, index=[str(m) for m in months]),
        "net_series": pd.Series(net, index=[str(m) for m in months]),
        "holdings_last": holdings[-1] if holdings else [],
    }


def equal_weight_benchmark(returns: pd.DataFrame, start: str | None = None, end: str | None = None) -> dict:
    r = returns.mean(axis=1).dropna()
    if start:
        r = r[[str(m) >= start for m in r.index]]
    if end:
        r = r[[str(m) <= end for m in r.index]]
    values = r.values
    return {
        "n_months": int(len(values)),
        "ann_return": float((1 + values).prod() ** (12 / len(values)) - 1),
        "ann_vol": float(values.std(ddof=1) * np.sqrt(12)),
        "sharpe": sharpe(values),
        "max_drawdown": max_drawdown(values),
        "nw_t_stat": newey_west_t(values),
        "series": r,
    }
