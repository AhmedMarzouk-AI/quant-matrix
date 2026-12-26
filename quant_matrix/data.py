"""Load the Ken French 49 industry portfolios, monthly value-weighted returns.

The file is a fixed-format text file with several tables in it. Only the first
one is used: value-weighted monthly returns per industry, which start in 1926.
Equal-weighted returns and the annual tables are deliberately ignored.
"""

from __future__ import annotations

import pathlib
import re

import numpy as np
import pandas as pd

HEADER = "Average Value Weighted Returns -- Monthly"
MONTH_ROW = re.compile(r"^\s*\d{6}\s*,")


def parse_industry_csv(text: str) -> pd.DataFrame:
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if HEADER in line)
    header_line = lines[start + 1]
    names = [n.strip() for n in header_line.split(",")]
    rows = []
    for line in lines[start + 2:]:
        if not MONTH_ROW.match(line):
            break
        rows.append([c.strip() for c in line.split(",")])
    frame = pd.DataFrame(rows, columns=names)
    frame = frame.set_index(names[0])
    frame.index = pd.PeriodIndex(frame.index.str.strip(), freq="M")
    frame = frame.apply(pd.to_numeric, errors="coerce")
    frame[frame <= -99] = np.nan  # the file's missing-data sentinel
    frame = frame / 100.0  # percent to decimal
    return frame.sort_index()


def load_industry_returns(path: str | pathlib.Path) -> pd.DataFrame:
    path = pathlib.Path(path)
    text = path.read_text(encoding="latin-1")
    return parse_industry_csv(text)
