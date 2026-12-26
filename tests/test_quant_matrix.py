"""Run with: python -m unittest discover -s tests -v"""

from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from quant_matrix.backtest import (
    equal_weight_benchmark,
    form_weights,
    max_drawdown,
    newey_west_t,
    run_factor_backtest,
    sharpe,
)
from quant_matrix.data import parse_industry_csv
from quant_matrix.factors import build_factor_panel, cross_section_z

DATA = pathlib.Path(__file__).resolve().parents[1] / "data" / "49_Industry_Portfolios.csv"


def synthetic_returns(n_months=120, n_assets=20, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.period_range("2000-01", periods=n_months, freq="M")
    cols = [f"ind{i}" for i in range(n_assets)]
    return pd.DataFrame(rng.normal(0.008, 0.05, size=(n_months, n_assets)), index=idx, columns=cols)


class TestFactorsHaveNoLookahead(unittest.TestCase):
    def test_truncated_panel_matches_full_panel(self):
        returns = synthetic_returns()
        full = build_factor_panel(returns)
        cutoff = returns.index[80]
        truncated = build_factor_panel(returns.loc[:cutoff])
        for name in full:
            a = full[name].loc[cutoff]
            b = truncated[name].loc[cutoff]
            pd.testing.assert_series_equal(a, b, check_names=False, atol=1e-12)

    def test_score_uses_only_past_returns(self):
        returns = synthetic_returns()
        panel = build_factor_panel(returns)
        month = returns.index[60]
        before = panel["reversal_1m"].loc[month].copy()
        mutated = returns.copy()
        mutated.loc[month] = mutated.loc[month] + 0.5  # change this month's return
        after = build_factor_panel(mutated)["reversal_1m"].loc[month]
        # Reversal at month t is -return(t-1), so changing month t must not move it.
        pd.testing.assert_series_equal(before, after, check_names=False)


class TestWeights(unittest.TestCase):
    def test_long_short_is_dollar_neutral(self):
        scores = pd.Series(np.arange(10, dtype=float), index=list("abcdefghij"))
        w = form_weights(scores, n_long=3, n_short=3)
        self.assertAlmostEqual(w.sum(), 0.0)
        self.assertAlmostEqual(w.abs().sum(), 2.0)
        self.assertAlmostEqual(w["j"], 1 / 3)

    def test_long_only(self):
        scores = pd.Series(np.arange(10, dtype=float), index=list("abcdefghij"))
        w = form_weights(scores, n_long=2, n_short=0)
        self.assertAlmostEqual(w.sum(), 1.0)
        self.assertEqual(int((w > 0).sum()), 2)


class TestStatistics(unittest.TestCase):
    def test_sharpe_scales(self):
        r = np.full(24, 0.01)
        self.assertEqual(sharpe(r), 0.0)  # zero variance

    def test_max_drawdown(self):
        r = np.array([0.10, -0.50, 0.05])
        self.assertAlmostEqual(max_drawdown(r), -0.5, places=6)

    def test_newey_west_close_to_plain_t_when_uncorrelated(self):
        rng = np.random.default_rng(1)
        r = rng.normal(0.005, 0.04, 600)
        plain = r.mean() / (r.std(ddof=1) / np.sqrt(len(r)))
        nw = newey_west_t(r, lag=6)
        self.assertLess(abs(nw - plain) / abs(plain), 0.25)


class TestBacktestPlumbing(unittest.TestCase):
    def test_costs_reduce_returns(self):
        returns = synthetic_returns()
        scores = cross_section_z(returns.shift(1))
        free = run_factor_backtest(returns, scores, n_long=5, n_short=5, cost_bps=0.0)
        charged = run_factor_backtest(returns, scores, n_long=5, n_short=5, cost_bps=50.0)
        self.assertGreater(free["ann_return_net"], charged["ann_return_net"])
        self.assertEqual(free["ann_return_net"], free["ann_return_gross"])

    def test_benchmark_is_the_cross_sectional_mean(self):
        returns = synthetic_returns()
        bench = equal_weight_benchmark(returns)
        self.assertEqual(bench["n_months"], len(returns))
        self.assertAlmostEqual(float(bench["series"].iloc[0]), float(returns.iloc[0].mean()), places=12)


class TestParser(unittest.TestCase):
    def test_real_file_if_present(self):
        if not DATA.exists():
            self.skipTest("data file not downloaded")
        text = DATA.read_text(encoding="latin-1")
        frame = parse_industry_csv(text)
        self.assertGreater(frame.shape[1], 40)
        self.assertLess(frame.shape[1], 60)
        self.assertTrue((frame.index[0] < frame.index[-1]))
        # Decimal, not percent: the typical month is a couple of percent, and the
        # file's -99.99 missing sentinel is gone. Extreme single months in 1932
        # genuinely reach +300%, so the check is on the median, not the max.
        self.assertLess(float(frame.abs().median().median()), 0.10)
        self.assertFalse(bool((frame <= -0.99).any().any()))


if __name__ == "__main__":
    unittest.main()
