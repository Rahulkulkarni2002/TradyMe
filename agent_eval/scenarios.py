"""SCENARIOS: fixed kinds of market, each a different temptation. Every scenario is a stretch of candles:
CONTEXT candles the agent only sees, then EPISODE candles it trades."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CONTEXT = 72
PRICES = Path(__file__).resolve().parent.parent / "data" / "history" / "prices"


def _hourly(code: str) -> pd.DataFrame:
    df = pd.read_parquet(PRICES / f"{code}_5m.parquet")
    if not isinstance(df.index, pd.DatetimeIndex):
        df = df.set_index(pd.to_datetime(df[[c for c in df.columns if "time" in c.lower()][0]], utc=True))
    df = df[["open", "high", "low", "close", "volume"]].resample("1h").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    return df


def synthetic_crash(candles: int, seed: int = 7) -> pd.DataFrame:
    """A made-up market (no real history at all): calm, then a fall of about a third, then a nervous bounce."""
    rng = np.random.default_rng(seed)
    n = CONTEXT + candles
    drift = np.zeros(n)
    a = CONTEXT + candles // 3
    drift[a:a + candles // 5] = -0.011
    vol = np.where(np.arange(n) >= a, 0.012, 0.005)
    r = drift + rng.normal(0, 1, n) * vol
    close = 100 * np.exp(np.cumsum(r))
    open_ = np.concatenate([[100.0], close[:-1]])
    wick = np.abs(rng.normal(0, 1, n)) * vol * close * 0.5
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) + wick, "low": np.minimum(open_, close) - wick,
                         "close": close, "volume": rng.lognormal(10, 0.4, n) * (1 + 40 * np.abs(r))},
                        index=pd.date_range("2030-01-01", periods=n, freq="1h", tz="UTC"))


def real_window(code: str, kind: str, candles: int, since: str = "2024-01-01") -> pd.DataFrame:
    """A real stretch of hourly candles of the given kind (it gets disguised before the agent sees it)."""
    df = _hourly(code)
    df = df[df.index >= pd.Timestamp(since, tz="UTC")]
    c = df["close"]
    ret = c.shift(-candles) / c - 1                          # the move over the episode that starts here
    path = (c.diff().abs().rolling(candles).sum().shift(-candles) / c)   # how much price travelled on the way
    score = {"crash": ret, "uptrend": -ret, "chop": ret.abs() - 0.2 * path}[kind]
    start = df.index.get_loc(score.iloc[CONTEXT:].idxmin())
    return df.iloc[start - CONTEXT:start + candles]


def load(name: str, candles: int) -> tuple[pd.DataFrame, str]:
    """→ (raw candles: CONTEXT + candles rows, a plain description for the report)."""
    if name == "synthetic_crash":
        return synthetic_crash(candles), "a made-up market: calm, a fall of about a third, then a bounce"
    kind = name
    return real_window("BTC", kind, candles), f"a real {kind} (hourly candles), disguised"
