"""Factor construction. Every factor at month t uses returns up to t-1 only."""

from __future__ import annotations

import numpy as np
import pandas as pd


def cross_section_z(frame: pd.DataFrame) -> pd.DataFrame:
    """Z-score each row across columns, ignoring missing values."""
    mu = frame.mean(axis=1)
    sd = frame.std(axis=1, ddof=0).replace(0, np.nan)
    return frame.sub(mu, axis=0).div(sd, axis=0)


def build_factor_panel(returns: pd.DataFrame, min_history: int = 36) -> dict[str, pd.DataFrame]:
    """Return {factor_name: DataFrame[month, industry]} of cross-sectional z-scores.

    A factor value used to trade month t is built from returns in months
    t-1 and earlier, so the panel is shifted by one month before it is z-scored.
    """
    r = returns
    # Momentum: the 11-month return from t-12 to t-2. The shift(2) skips the most
    # recent month, which is the part of momentum that reverses.
    mom_raw = (1 + r).rolling(11).apply(np.prod, raw=True).shift(2) - 1
    # Short-term reversal: last month's return, negated.
    strev_raw = -r.shift(1)
    # Low volatility: trailing 36-month volatility, negated.
    lowvol_raw = -r.rolling(min_history).std().shift(1)

    panel = {
        "momentum_12_1": cross_section_z(mom_raw),
        "reversal_1m": cross_section_z(strev_raw),
        "low_vol_36m": cross_section_z(lowvol_raw),
    }
    composite = sum(panel.values()) / len(panel)
    panel["composite"] = cross_section_z(composite)
    return panel


def factor_snapshot(panel: dict[str, pd.DataFrame], month) -> pd.Series:
    """One month's factor z-scores, stacked by industry, for inspection."""
    return pd.Series({name: frame.loc[month].to_dict() for name, frame in panel.items()})
