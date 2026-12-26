"""quant_matrix: cross-sectional factor research on industry portfolios."""

from .data import load_industry_returns
from .factors import build_factor_panel, cross_section_z
from .backtest import run_factor_backtest, sharpe, max_drawdown, newey_west_t

__all__ = [
    "load_industry_returns",
    "build_factor_panel",
    "cross_section_z",
    "run_factor_backtest",
    "sharpe",
    "max_drawdown",
    "newey_west_t",
]
__version__ = "0.1.0"
