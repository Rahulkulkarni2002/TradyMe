"""OUTSIDE INFORMATION for gold and forex: free daily US numbers from FRED (the St. Louis Fed's data site, no key needed).

    python -m research.macro        download / refresh   → data/history/news/macro_daily.parquet

  DGS10    US 10-year interest rate            DGS2     US 2-year interest rate
  DFII10   US 10-year REAL interest rate (after inflation): the number gold follows most closely
  T10Y2Y   10-year minus 2-year rate           VIXCLS   the stock market's fear index
  USEPUINDXD  news-based US economic policy uncertainty (Baker, Bloom, Davis)   WLEMUINDXD  news-based stock market uncertainty

These are daily closing values. A candle on day T only ever sees values up to day T − 1 (yesterday's close), so
nothing from the future is used. (Live, FRED publishes a day late; the app would need a faster source for these.)
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from . import store

SERIES = ["DGS10", "DGS2", "DFII10", "T10Y2Y", "VIXCLS"]
NEWS = ["USEPUINDXD", "WLEMUINDXD"]                      # day 8: daily NEWS-based uncertainty indexes (counts of newspaper stories)
PATH = store.NEWS / "macro_daily.parquet"
URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={id}&cosd=2013-01-01"


def download() -> pd.DataFrame:
    import requests
    cols = {}
    for sid in SERIES + NEWS:
        r = requests.get(URL.format(id=sid), timeout=60)
        r.raise_for_status()
        d = pd.read_csv(io.StringIO(r.text))
        cols[sid] = pd.to_numeric(d.iloc[:, 1], errors="coerce").set_axis(pd.to_datetime(d.iloc[:, 0]))
        print(f"   {sid}: {cols[sid].notna().sum():,} days, up to {cols[sid].dropna().index.max().date()}", flush=True)
    D = pd.DataFrame(cols).sort_index().dropna(how="all")
    PATH.parent.mkdir(parents=True, exist_ok=True)
    D.to_parquet(PATH)
    return D


def inputs(index: pd.DatetimeIndex, series: list[str] | None = None) -> pd.DataFrame:
    """Inputs for candles at `index`: for each number, where it stands against the last 60 days, and its change over
    1, 5 and 20 days (in units of a normal day's change). Empty table when the file is not on this computer."""
    if not PATH.exists():
        return pd.DataFrame(index=index)
    D = pd.read_parquet(PATH)
    D = D[[c for c in (series or SERIES) if c in D.columns]].ffill(limit=5)
    if D.empty:
        return pd.DataFrame(index=index)
    out = {}
    for sid in D.columns:
        s = D[sid]
        day = s.diff().rolling(60, min_periods=20).std().replace(0, np.nan)
        out[f"mac_{sid}_level"] = ((s - s.rolling(60, min_periods=20).mean()) / s.rolling(60, min_periods=20).std().replace(0, np.nan)).clip(-5, 5)
        for n in (1, 5, 20):
            out[f"mac_{sid}_chg{n}"] = ((s - s.shift(n)) / (day * np.sqrt(n))).clip(-6, 6)
    F = pd.DataFrame(out)
    F.index = (F.index + pd.Timedelta(days=1)).tz_localize("UTC")          # day D's close is usable from day D + 1
    F = F[~F.index.duplicated()].sort_index()
    idx = index if index.tz is not None else index.tz_localize("UTC")
    return F.reindex(idx.normalize().unique(), method="ffill", limit=6).reindex(idx.normalize()).set_axis(index).astype("float32")


if __name__ == "__main__":
    print("⬇️  daily US rates and fear index from FRED", flush=True)
    D = download()
    print(f"💾 saved {PATH}  ({len(D):,} days)")
