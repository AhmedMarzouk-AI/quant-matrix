#!/usr/bin/env python3
"""Fetch the Ken French 49 industry portfolios file into data/."""

from __future__ import annotations

import io
import pathlib
import sys
import urllib.request
import zipfile

URL = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
       "49_Industry_Portfolios_CSV.zip")
OUT = pathlib.Path(__file__).resolve().parents[1] / "data" / "49_Industry_Portfolios.csv"


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        print(f"already present: {OUT}")
        return 0
    print(f"downloading {URL}")
    with urllib.request.urlopen(URL, timeout=120) as response:
        blob = response.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        name = zf.namelist()[0]
        OUT.write_bytes(zf.read(name))
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
