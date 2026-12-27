"""THE IDEA LAB: an automatic tester that keeps trying new ideas for the up / down model.

    python -m research.idea_lab                 test every idea that has not been tested yet, on every kind of market
    python -m research.idea_lab --board         only show the scoreboard
    python -m research.idea_lab --only gold     one kind of market (crypto / gold / forex)
    python -m research.idea_lab --ideas rsi session        only these ideas
    python -m research.idea_lab --group short   the 5 to 30 minute candles instead of 1 hour and 3 hours

What it does for each idea, for each kind of market:
  * trains the model the app uses now (support / resistance + candle patterns) and the same model PLUS the idea,
    on the SAME random sample of history, several times;
  * two unseen years: learn up to 2024 → test on 2025, learn up to 2025 → test on 2026;
  * counts how often the confident calls (≥ 55% sure) were right.

An idea only "HELPS" if it beats the current model in most runs on BOTH years. With many ideas tested, a few will look
good by luck in one year, so one good year is not enough. The lab never changes the app's model: it only reports.

It saves after every run. If it stops, start the same command again and it goes on from where it stopped.

TO ADD AN IDEA: write a function below that takes the candles and returns a table of new inputs (one row per candle,
using only that candle and earlier ones), and put  @idea("name", "what it is")  above it.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import pandas as pd

from engine.markets import MARKETS
from . import labels, store
from .league import RESULTS
from .pooled import MAIN
from .simple_model import CHART, GROUPS, simple_inputs
from .strategy_league import HOLDOUT_START, new_model, prepare
from .universal import GAP, T25, targets, with_extra

IDEAS: dict = {}                                           # name → (what it is, function)
EXAMS = {"2025": (T25, HOLDOUT_START), "2026": (HOLDOUT_START, None)}


def idea(name: str, what: str):
    def add(fn):
        IDEAS[name] = (what, fn)
        return fn
    return add


def _atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean().replace(0, np.nan)


# ───────────────────────────── the ideas ─────────────────────────────

@idea("session", "time of day and day of week (London / New York hours behave differently)")
def _session(df, V):
    h, d = df.index.hour + df.index.minute / 60, df.index.dayofweek
    return pd.DataFrame({"hour_sin": np.sin(2 * np.pi * h / 24), "hour_cos": np.cos(2 * np.pi * h / 24),
                         "day_sin": np.sin(2 * np.pi * d / 7), "day_cos": np.cos(2 * np.pi * d / 7)}, index=df.index)


@idea("round_numbers", "how close price is to a round number (like 2,000 or 1.1000)")
def _round(df, V):
    c, a = df["close"], _atr(df)
    step = 10.0 ** np.floor(np.log10(c.clip(lower=1e-9)))            # 67,340 → 10,000 ; 1.0852 → 1
    out = {}
    for name, s in (("big", step / 2), ("small", step / 20)):
        near = (c / s).round() * s
        out[f"round_{name}"] = ((c - near) / a).clip(-20, 20)
    return pd.DataFrame(out, index=df.index)


@idea("yesterday_levels", "distance to yesterday's high, low and close")
def _yesterday(df, V):
    day = df.index.normalize()
    a, c = _atr(df), df["close"]
    g = df.groupby(day).agg(high=("high", "max"), low=("low", "min"), close=("close", "last")).shift(1)
    out = {f"yday_{k}": ((c - pd.Series(day, index=df.index).map(g[k])) / a).clip(-30, 30) for k in g}
    return pd.DataFrame(out, index=df.index)


@idea("trend_averages", "price against its 50 and 200 candle averages (the trend)")
def _trend(df, V):
    c, a = df["close"], _atr(df)
    e50, e200 = c.ewm(span=50).mean(), c.ewm(span=200).mean()
    return pd.DataFrame({"vs_avg50": ((c - e50) / a).clip(-30, 30), "vs_avg200": ((c - e200) / a).clip(-60, 60),
                         "avg50_over_200": (e50 > e200).astype(float), "avg50_slope": (e50.diff(10) / a).clip(-20, 20)}, index=df.index)


@idea("rsi", "RSI: overbought / oversold")
def _rsi(df, V):
    d = df["close"].diff()
    up, dn = d.clip(lower=0).ewm(alpha=1 / 14).mean(), (-d.clip(upper=0)).ewm(alpha=1 / 14).mean()
    r = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    return pd.DataFrame({"rsi": r, "rsi_high": (r > 70).astype(float), "rsi_low": (r < 30).astype(float), "rsi_turn": r.diff(3)}, index=df.index)


@idea("volume_spike", "unusually big volume, and which way the candle went on it")
def _volume(df, V):
    if "volume" not in df or not (df["volume"] > 0).any():
        return pd.DataFrame(index=df.index)
    rel = (df["volume"] / df["volume"].rolling(20).mean().replace(0, np.nan)).clip(0, 20)
    way = np.sign(df["close"] - df["open"])
    return pd.DataFrame({"vol_rel": rel, "vol_spike_way": (rel > 2) * way, "vol_trend": rel.rolling(5).mean()}, index=df.index)


@idea("candle_streak", "how many candles in a row closed the same colour, and how far price ran")
def _streak(df, V):
    way = np.sign(df["close"] - df["open"])
    run = way.groupby((way != way.shift()).cumsum()).cumcount() + 1
    a = _atr(df)
    return pd.DataFrame({"streak": (run * way).clip(-12, 12), "run_3": (df["close"].diff(3) / a).clip(-15, 15),
                         "run_10": (df["close"].diff(10) / a).clip(-30, 30)}, index=df.index)


@idea("candle_shape", "the raw shape of the last candles: body and wicks (instead of named patterns)")
def _shape(df, V):
    o, h, l, c = (df[k] for k in ("open", "high", "low", "close"))
    rng, a = (h - l).replace(0, np.nan), _atr(df)
    out = {}
    for lag in (0, 1, 2):
        out[f"body_{lag}"] = ((c - o) / rng).shift(lag)
        out[f"wick_up_{lag}"] = ((h - np.maximum(o, c)) / rng).shift(lag)
        out[f"wick_down_{lag}"] = ((np.minimum(o, c) - l) / rng).shift(lag)
        out[f"size_{lag}"] = (rng / a).clip(0, 10).shift(lag)
    return pd.DataFrame(out, index=df.index)


@idea("price_gap", "fair value gap: a 3-candle jump that left an empty space")
def _gap(df, V):
    a = _atr(df)
    up = ((df["low"] - df["high"].shift(2)) / a).clip(lower=0, upper=10)
    dn = ((df["low"].shift(2) - df["high"]) / a).clip(lower=0, upper=10)
    return pd.DataFrame({"gap_up": up, "gap_down": dn, "gap_up_recent": up.rolling(6).max(), "gap_down_recent": dn.rolling(6).max()}, index=df.index)


@idea("breakout_20", "price closing above the highest high / below the lowest low of the last 20 candles")
def _breakout(df, V):
    hi, lo, c, a = df["high"].rolling(20).max().shift(1), df["low"].rolling(20).min().shift(1), df["close"], _atr(df)
    return pd.DataFrame({"brk_up": (c > hi).astype(float), "brk_down": (c < lo).astype(float),
                         "place_in_20": ((c - lo) / (hi - lo).replace(0, np.nan)).clip(-1, 2), "width_20": ((hi - lo) / a).clip(0, 40)}, index=df.index)


@idea("bollinger", "Bollinger bands: where price sits in the band, and how tight the band is (squeeze)")
def _boll(df, V):
    c = df["close"]
    m, s = c.rolling(20).mean(), c.rolling(20).std().replace(0, np.nan)
    width = 4 * s / m
    return pd.DataFrame({"bb_place": ((c - m) / (2 * s)).clip(-3, 3), "bb_width": width / width.rolling(100).mean(),
                         "bb_squeeze": (width < width.rolling(100).quantile(0.2)).astype(float)}, index=df.index)


@idea("chart_12", "the 12 older chart patterns (head and shoulders, double top / bottom, wedges, triangles, flags)")
def _chart12(df, V):
    return V[[c for c in CHART if c in V]].astype("float32")


@idea("chart_new_8", "the 8 newer chart patterns (triple top / bottom, triangle, rectangle, cup, rounding, channel, broadening)")
def _chart8(df, V):
    from . import more_patterns
    return more_patterns.inputs(df)


@idea("liquidity_sweep", "stop hunt: a wick pokes past the last 20 candles' high / low and the candle closes back inside")
def _sweep(df, V):
    a = _atr(df)
    hi, lo = df["high"].rolling(20).max().shift(1), df["low"].rolling(20).min().shift(1)
    up = ((df["high"] > hi) & (df["close"] < hi)).astype(float)          # swept the highs, closed back under → bearish
    dn = ((df["low"] < lo) & (df["close"] > lo)).astype(float)           # swept the lows, closed back above → bullish
    return pd.DataFrame({"sweep_high": up.rolling(3).max(), "sweep_low": dn.rolling(3).max(),
                         "sweep_high_depth": (up * (df["high"] - hi) / a).clip(0, 10).rolling(3).max(),
                         "sweep_low_depth": (dn * (lo - df["low"]) / a).clip(0, 10).rolling(3).max()}, index=df.index)


@idea("macd", "MACD: fast average minus slow average, its signal line and histogram")
def _macd(df, V):
    c, a = df["close"], _atr(df)
    line = c.ewm(span=12).mean() - c.ewm(span=26).mean()
    hist = line - line.ewm(span=9).mean()
    return pd.DataFrame({"macd_line": (line / a).clip(-20, 20), "macd_hist": (hist / a).clip(-10, 10), "macd_hist_turn": (hist.diff(3) / a).clip(-10, 10),
                         "macd_cross": np.sign(hist) - np.sign(hist.shift(1))}, index=df.index)


@idea("vwap_distance", "distance from VWAP (the average price paid today, weighted by volume)")
def _vwap(df, V):
    a = _atr(df)
    vol = df["volume"] if "volume" in df and (df["volume"] > 0).any() else pd.Series(1.0, index=df.index)
    tp, day = (df["high"] + df["low"] + df["close"]) / 3, df.index.normalize()
    today = (tp * vol).groupby(day).cumsum() / vol.groupby(day).cumsum().replace(0, np.nan)
    roll = (tp * vol).rolling(50).sum() / vol.rolling(50).sum().replace(0, np.nan)
    return pd.DataFrame({"vwap_today": ((df["close"] - today) / a).clip(-20, 20), "vwap_50": ((df["close"] - roll) / a).clip(-20, 20),
                         "vwap_cross": np.sign(df["close"] - today) - np.sign(df["close"].shift(1) - today.shift(1))}, index=df.index)


@idea("narrow_range", "NR7 / NR4 (the smallest candle of the last 7 / 4) and inside bars: quiet before a move")
def _narrow(df, V):
    rng = df["high"] - df["low"]
    nr7, nr4 = (rng <= rng.rolling(7).min()).astype(float), (rng <= rng.rolling(4).min()).astype(float)
    inside = ((df["high"] <= df["high"].shift(1)) & (df["low"] >= df["low"].shift(1))).astype(float)
    place = ((df["close"] - df["low"]) / rng.replace(0, np.nan) - 0.5) * 2          # −1 closed at the low … +1 at the high
    return pd.DataFrame({"nr7": nr7, "nr4": nr4, "inside_bar": inside, "nr7_close_side": nr7 * place, "inside_close_side": inside * place,
                         "quiet_5": nr7.rolling(5).sum()}, index=df.index)


@idea("fear_greed_yesterday", "crypto fear & greed index, but only YESTERDAY's value and its 7-day change (a safe check that nothing leaks)")
def _fg_yesterday(df, V):
    f = store.NEWS / "fear_greed_daily.parquet"
    if not f.exists():
        return pd.DataFrame(index=df.index)
    daily = pd.read_parquet(f)["fear_greed"]
    daily.index = pd.to_datetime(daily.index, utc=True).normalize()
    daily = daily[~daily.index.duplicated()].sort_index().shift(1)          # yesterday's number: certainly known all of today
    day = df.index.normalize()
    return pd.DataFrame({"fg_yday": daily.reindex(day).to_numpy(), "fg_yday_chg7": (daily - daily.shift(7)).reindex(day).to_numpy()}, index=df.index)


def _per_day(df) -> int:
    step = (df.index[1] - df.index[0]).total_seconds() if len(df) > 1 else 3600
    return max(1, int(round(86400 / step)))


@idea("multi_day_momentum", "the bigger trend: price change over the last 3, 7, 14 and 30 days, and distance from the 30-day high / low")
def _days_momentum(df, V):
    c, d = np.log(df["close"]), _per_day(df)
    out = {f"mom_{n}d": (c - c.shift(n * d)).clip(-1, 1) for n in (3, 7, 14, 30)}
    hi, lo = df["high"].rolling(30 * d).max(), df["low"].rolling(30 * d).min()
    out["place_30d"] = ((df["close"] - lo) / (hi - lo).replace(0, np.nan)).clip(0, 1)
    return pd.DataFrame(out, index=df.index)


@idea("realized_variance", "how wild the last day / week was, split into up-moves and down-moves, and the biggest single jump")
def _variance(df, V):
    r, d = np.log(df["close"]).diff(), _per_day(df)
    up, dn = (r.clip(lower=0) ** 2), (r.clip(upper=0) ** 2)
    v1, v7 = (r ** 2).rolling(d).sum(), (r ** 2).rolling(7 * d).sum()
    return pd.DataFrame({"var_1d_vs_7d": (v1 * 7 / v7.replace(0, np.nan)).clip(0, 20),
                         "var_up_share_1d": (up.rolling(d).sum() / v1.replace(0, np.nan)), "var_up_share_7d": (up.rolling(7 * d).sum() / v7.replace(0, np.nan)),
                         "jump_1d": (r.abs().rolling(d).max() / np.sqrt(v1.replace(0, np.nan) / d)).clip(0, 20),
                         "var_7d_level": np.log(v7.replace(0, np.nan)) - np.log(v7.replace(0, np.nan)).rolling(30 * d).mean()}, index=df.index)


@idea("futures_positions", "crypto futures: open interest, long / short ratios and the funding rate (what leveraged traders are doing)")
def _futures(df, V):
    from . import futures_features as ff
    from .flow import tf_seconds
    code, tf = CUR.get("code"), CUR.get("tf")
    try:
        f5 = ff.five_minute(code)
    except Exception:
        f5 = None
    if f5 is None or not len(f5):
        return pd.DataFrame(index=df.index)
    return ff.for_candles(df.index, tf_seconds(tf), f5).set_axis(df.index).dropna(axis=1, how="all")


@idea("buy_sell_pressure", "crypto: how much of the volume was aggressive buying against aggressive selling")
def _pressure(df, V):
    from . import flow
    code, tf = CUR.get("code"), CUR.get("tf")
    if not code or not (flow.FLOW / f"{code}_5m.parquet").exists():
        return pd.DataFrame(index=df.index)
    return flow.build(code, df, tf)


@idea("trend_or_chop", "Kaufman efficiency ratio and choppiness index: is price moving in a clean line or just chopping around")
def _chop(df, V):
    c, out = df["close"], {}
    pc = c.shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    for n in (10, 30):
        net, path = c - c.shift(n), c.diff().abs().rolling(n).sum().replace(0, np.nan)
        out[f"er_{n}"] = net / path                                             # −1 clean fall … +1 clean rise, near 0 = chop
        span = (df["high"].rolling(n).max() - df["low"].rolling(n).min()).replace(0, np.nan)
        out[f"chop_{n}"] = 100 * np.log10(tr.rolling(n).sum() / span) / np.log10(n)
    return pd.DataFrame(out, index=df.index)


@idea("market_structure", "higher highs / higher lows, and a break of structure (price closing past the last swing high or low)")
def _structure(df, V, k: int = 5):
    h, l, c, a = df["high"], df["low"], df["close"], _atr(df)
    # a swing is only known k candles after it happened, so everything is shifted by k
    sh = h.where(h == h.rolling(2 * k + 1, center=True).max()).shift(k).ffill()
    sl = l.where(l == l.rolling(2 * k + 1, center=True).min()).shift(k).ffill()
    prev_sh, prev_sl = sh.where(sh != sh.shift()).ffill().shift().where(sh != sh.shift()).ffill(), sl.where(sl != sl.shift()).ffill().shift().where(sl != sl.shift()).ffill()
    up, dn = ((c > sh) & (c.shift(1) <= sh)).astype(float), ((c < sl) & (c.shift(1) >= sl)).astype(float)
    return pd.DataFrame({"hh": (sh > prev_sh).astype(float) - (sh < prev_sh).astype(float), "hl": (sl > prev_sl).astype(float) - (sl < prev_sl).astype(float),
                         "break_up": up.rolling(4).max(), "break_down": dn.rolling(4).max(),
                         "to_swing_high": ((sh - c) / a).clip(-15, 15), "to_swing_low": ((c - sl) / a).clip(-15, 15)}, index=df.index)


@idea("pivot_points", "classic daily pivot points (pivot, R1, S1, R2, S2 from yesterday's high, low, close)")
def _pivots(df, V):
    day, a, c = df.index.normalize(), _atr(df), df["close"]
    g = df.groupby(day).agg(h=("high", "max"), l=("low", "min"), c=("close", "last")).shift(1)
    P = (g["h"] + g["l"] + g["c"]) / 3
    lv = {"p": P, "r1": 2 * P - g["l"], "s1": 2 * P - g["h"], "r2": P + g["h"] - g["l"], "s2": P - g["h"] + g["l"]}
    D = pd.DataFrame({k: ((c - pd.Series(day, index=df.index).map(v)) / a).clip(-30, 30) for k, v in lv.items()}, index=df.index).add_prefix("pivot_")
    D["pivot_nearest"] = D.abs().min(axis=1)
    return D


@idea("order_block", "order block: the last opposite candle before a strong move, and price coming back to it")
def _order_block(df, V):
    o, h, l, c, a = df["open"], df["high"], df["low"], df["close"], _atr(df)
    strong_up = (c - o > 1.5 * a) & (c.shift(1) < o.shift(1))            # big up candle right after a down candle
    strong_dn = (o - c > 1.5 * a) & (c.shift(1) > o.shift(1))
    bull_top, bull_bot = h.shift(1).where(strong_up).ffill(), l.shift(1).where(strong_up).ffill()
    bear_top, bear_bot = h.shift(1).where(strong_dn).ffill(), l.shift(1).where(strong_dn).ffill()
    age = lambda m: m.astype(int).groupby(m.cumsum()).cumcount().where(m.cumsum() > 0)
    return pd.DataFrame({"in_bull_block": ((l <= bull_top) & (c >= bull_bot)).astype(float), "in_bear_block": ((h >= bear_bot) & (c <= bear_top)).astype(float),
                         "to_bull_block": ((c - bull_top) / a).clip(-20, 20), "to_bear_block": ((bear_bot - c) / a).clip(-20, 20),
                         "bull_block_age": age(strong_up).clip(0, 200), "bear_block_age": age(strong_dn).clip(0, 200)}, index=df.index)


DOLLAR = {"EURUSD": -1, "GBPUSD": -1, "USDJPY": 1}                  # which way each pair moves when the US dollar gets stronger
_OTHER: dict = {}


def _other_close(code: str, tf: str, index) -> pd.Series | None:
    """Closing prices of ANOTHER market on the same candles (same candle times, so nothing from the future)."""
    if (code, tf) not in _OTHER:
        from . import features
        p = store.PRICES / f"{code}_5m.parquet"
        _OTHER[(code, tf)] = np.log(features.candles(store.load_prices(code), tf)["close"]) if p.exists() else None
    c = _OTHER[(code, tf)]
    return None if c is None else c.reindex(index, method="ffill", limit=_per_day(pd.DataFrame(index=index)))


@idea("dollar_strength", "the US dollar (from EUR/USD, GBP/USD, USD/JPY): its move over the last 1, 4, 12, 48 candles, and this market's move against it")
def _dollar(df, V):
    me, tf = CUR.get("code"), CUR.get("tf")
    parts = [sign * c for o, sign in DOLLAR.items() if o != me and tf and (c := _other_close(o, tf, df.index)) is not None]
    if not parts:
        return pd.DataFrame(index=df.index)
    usd, own, a = pd.concat(parts, axis=1).mean(axis=1), np.log(df["close"]), (_atr(df) / df["close"]).replace(0, np.nan)
    out = {}
    for n in (1, 4, 12, 48):
        u = (usd - usd.shift(n)) / (a * math.sqrt(n))
        out[f"usd_{n}"] = u.clip(-5, 5)
        out[f"vs_usd_{n}"] = ((own - own.shift(n)) / (a * math.sqrt(n)) + u * (DOLLAR.get(me, -1) * -1)).clip(-5, 5)
    return pd.DataFrame(out, index=df.index)


@idea("session_moves", "what price did in each session: move since the London open and since the New York open, place inside the Asian range, yesterday's New York move")
def _session_moves(df, V):
    c, a, h, day = df["close"], _atr(df).replace(0, np.nan), df.index.hour, df.index.normalize()
    out = {}
    for name, start in (("london", 7), ("newyork", 13)):
        opened = df["open"].where(h >= start).groupby(day).transform("first")      # the first candle of that session, today
        out[f"since_{name}"] = ((c - opened) / a).where(h >= start, 0.0).clip(-10, 10)
    asia = h < 7
    hi = df["high"].where(asia).groupby(day).transform("max")
    lo = df["low"].where(asia).groupby(day).transform("min")
    out["asia_place"] = ((c - lo) / (hi - lo).replace(0, np.nan)).where(~asia, 0.5).clip(-2, 3)
    ny = (h >= 13) & (h < 21)
    ny_move = (c.where(ny).groupby(day).last() - df["open"].where(ny).groupby(day).first()) / a.groupby(day).last()
    out["ny_yesterday"] = pd.Series(day, index=df.index).map(ny_move.shift(1)).clip(-10, 10)
    return pd.DataFrame(out, index=df.index)


@idea("abcd_harmonic", "AB=CD harmonic pattern: two equal legs with a pull-back between them; price finishing the second leg often turns")
def _abcd(df, V, k: int = 3):
    h, l, c = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    hi = (df["high"] == df["high"].rolling(2 * k + 1, center=True).max()).to_numpy()
    lo = (df["low"] == df["low"].rolling(2 * k + 1, center=True).min()).to_numpy()
    n = len(df)
    sig, done, pull = np.zeros(n), np.zeros(n), np.zeros(n)
    piv: list[tuple[int, float]] = []                      # alternating swings (+1 high / −1 low, price), newest last
    for i in range(n):
        j = i - k                                           # a swing is only known k candles after it happened
        if j >= k:
            for kind, flag, px in ((1, hi[j], h[j]), (-1, lo[j], l[j])):
                if flag:
                    if piv and piv[-1][0] == kind:          # two highs (or lows) in a row: keep the more extreme one
                        if (px - piv[-1][1]) * kind > 0:
                            piv[-1] = (kind, px)
                    else:
                        piv.append((kind, px))
            del piv[:-4]
        if len(piv) >= 3:
            (_, A), (_, B), (kc, C) = piv[-3:]
            ab = abs(A - B)
            if ab > 0:
                pull[i] = min(abs(C - B) / ab, 3.0)
                cd = (C - c[i]) * kc / ab                   # how much of the second leg is done (1 = equal legs)
                done[i] = float(np.clip(cd, -1, 3)) * kc    # + while falling from a high (a bullish pattern is forming)
                if 0.382 <= pull[i] <= 0.886 and 0.85 <= cd <= 1.3:
                    sig[i] = kc                             # finishing a fall → expect up (+1); finishing a rise → expect down (−1)
    return pd.DataFrame({"abcd_signal": pd.Series(sig, index=df.index).rolling(3, min_periods=1).apply(lambda x: x[np.abs(x).argmax()], raw=True),
                         "abcd_leg_done": done, "abcd_pullback": pull}, index=df.index)


@idea("candles_rare_5", "five candle patterns not in the model yet: three-line strike, abandoned baby, belt hold, tasuki gap, counterattack")
def _rare_candles(df, V):
    o, h, l, c = (df[x] for x in ("open", "high", "low", "close"))
    body, rng = c - o, (h - l).replace(0, np.nan)
    a = _atr(df)
    up, dn = body > 0, body < 0
    big = body.abs() > 0.6 * a
    small = body.abs() < 0.25 * rng
    trend = (c.shift(1) - c.shift(6)) / a                   # where price came from, before the pattern
    P = {}
    # three-line strike: three candles one way, then one big candle that wipes all three out (Bulkowski: reversal)
    dn3 = dn.shift(1) & dn.shift(2) & dn.shift(3) & (c.shift(1) < c.shift(2)) & (c.shift(2) < c.shift(3))
    up3 = up.shift(1) & up.shift(2) & up.shift(3) & (c.shift(1) > c.shift(2)) & (c.shift(2) > c.shift(3))
    P["three_line_strike"] = (dn3 & up & (c > o.shift(3))).astype(float) - (up3 & dn & (c < o.shift(3))).astype(float)
    # abandoned baby: a tiny candle that gaps away from both neighbours, then a strong candle back
    P["abandoned_baby"] = ((dn.shift(2) & big.shift(2) & small.shift(1) & (h.shift(1) < l.shift(2)) & (h.shift(1) < l) & up).astype(float)
                           - (up.shift(2) & big.shift(2) & small.shift(1) & (l.shift(1) > h.shift(2)) & (l.shift(1) > h) & dn).astype(float))
    # belt hold: after a move, a big candle that opens at its extreme and runs the other way
    P["belt_hold"] = ((up & big & ((o - l) < 0.05 * rng) & (trend < -1)).astype(float) - (dn & big & ((h - o) < 0.05 * rng) & (trend > 1)).astype(float))
    # tasuki gap: a gap in the trend direction that the next candle fails to close (continuation)
    P["tasuki_gap"] = ((up.shift(2) & up.shift(1) & (l.shift(1) > h.shift(2)) & dn & (o > o.shift(1)) & (c > h.shift(2))).astype(float)
                       - (dn.shift(2) & dn.shift(1) & (h.shift(1) < l.shift(2)) & up & (o < o.shift(1)) & (c < l.shift(2))).astype(float))
    # counterattack: two big opposite candles that close at the same price
    same = (c - c.shift(1)).abs() < 0.1 * a
    P["counterattack"] = ((dn.shift(1) & big.shift(1) & up & big & same & (trend < -1)).astype(float)
                          - (up.shift(1) & big.shift(1) & dn & big & same & (trend > 1)).astype(float))
    D = pd.DataFrame(P, index=df.index)
    D = D.rolling(3, min_periods=1).apply(lambda x: x[np.abs(x).argmax()], raw=True)      # held for 3 candles, like the other patterns
    D["rare_sum"] = D.sum(axis=1)
    return D.add_prefix("cdl2_")


FOMC = """2015-01-28 2015-03-18 2015-04-29 2015-06-17 2015-07-29 2015-09-17 2015-10-28 2015-12-16 2016-01-27 2016-03-16 2016-04-27 2016-06-15
2016-07-27 2016-09-21 2016-11-02 2016-12-14 2017-02-01 2017-03-15 2017-05-03 2017-06-14 2017-07-26 2017-09-20 2017-11-01 2017-12-13 2018-01-31
2018-03-21 2018-05-02 2018-06-13 2018-08-01 2018-09-26 2018-11-08 2018-12-19 2019-01-30 2019-03-20 2019-05-01 2019-06-19 2019-07-31 2019-09-18
2019-10-30 2019-12-11 2020-01-29 2020-04-29 2020-06-10 2020-07-29 2020-09-16 2020-11-05 2020-12-16 2021-01-27 2021-03-17 2021-04-28 2021-06-16
2021-07-28 2021-09-22 2021-11-03 2021-12-15 2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14 2023-02-01
2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13 2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18
2024-11-07 2024-12-18 2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10 2026-01-28 2026-03-18 2026-04-29
2026-06-17 2026-07-29 2026-09-16 2026-10-28 2026-12-09 2027-01-27 2027-03-17""".split()   # scheduled US rate decisions, 2:00 pm New York (checked against the Fed's official calendar, 11 Dec 2026)


def _news_times() -> dict:
    """SCHEDULED news only: the time is known weeks ahead, so 'hours until the next one' uses nothing from the future."""
    fomc = pd.DatetimeIndex([pd.Timestamp(f"{d} 14:00", tz="America/New_York") for d in FOMC]).tz_convert("UTC")
    months = pd.date_range("2014-12-01", "2027-03-01", freq="MS")
    jobs = pd.DatetimeIndex([pd.Timestamp(f"{(m + pd.offsets.Week(weekday=4) if m.weekday() != 4 else m).date()} 08:30", tz="America/New_York")
                             for m in months]).tz_convert("UTC")           # US jobs report: first Friday of the month, 8:30 am New York
    return {"fed": fomc, "jobs": jobs}


@idea("news_times", "scheduled US news (rate decision, jobs report): hours until the next one, hours since the last one, and the move since it")
def _news(df, V):
    t, c, a = df.index, df["close"], _atr(df).replace(0, np.nan)
    step = (t[1] - t[0]) if len(t) > 1 else pd.Timedelta(hours=1)
    end = t + step                                          # a candle is known at its close
    out = {}
    for name, ev in _news_times().items():
        ev = ev.tz_convert(t.tz) if t.tz is not None else ev.tz_localize(None)
        nxt = ev.searchsorted(end, side="left")             # first event at or after this candle's close
        to = np.array([(ev[i] - e).total_seconds() / 3600 if i < len(ev) else 999 for i, e in zip(nxt, end)])
        since = np.array([(e - ev[i - 1]).total_seconds() / 3600 if i > 0 else 999 for i, e in zip(nxt, end)])
        out[f"news_{name}_in"] = np.clip(to, 0, 96)
        out[f"news_{name}_ago"] = np.clip(since, 0, 96)
        last = pd.Series(np.where(nxt > 0, ev.asi8[np.clip(nxt - 1, 0, len(ev) - 1)], -1), index=t)
        ref = c.shift(1).where(last != last.shift(1)).groupby(last).transform("first")     # the price just before the news came out
        out[f"news_{name}_move"] = ((c - ref) / a).where(since <= 24, 0.0).fillna(0.0).clip(-15, 15)
    return pd.DataFrame(out, index=t)


def _swings(df, k: int = 3) -> list[tuple[int, int, float]]:
    """Alternating swing highs (+1) and lows (−1) as (candle where it became KNOWN, kind, price): k candles after it happened."""
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    hi = (df["high"] == df["high"].rolling(2 * k + 1, center=True).max()).to_numpy()
    lo = (df["low"] == df["low"].rolling(2 * k + 1, center=True).min()).to_numpy()
    out: list[tuple[int, int, float]] = []
    for j in range(k, len(df) - k):
        for kind, flag, px in ((1, hi[j], h[j]), (-1, lo[j], l[j])):
            if flag:
                if out and out[-1][1] == kind:
                    if (px - out[-1][2]) * kind > 0:
                        out[-1] = (j + k, kind, px)
                else:
                    out.append((j + k, kind, px))
    return out


@idea("quasimodo", "quasimodo (over and under): a higher high then a lower low breaks the trend; price coming back to the old high is a sell zone (mirror for buys)")
def _quasimodo(df, V):
    c, a = df["close"].to_numpy(), _atr(df).to_numpy()
    n = len(df)
    level, side = np.full(n, np.nan), np.zeros(n)
    sw = _swings(df)
    for i in range(3, len(sw)):
        (_, k1, p1), (_, _, p2), (_, _, p3), (t4, _, p4) = sw[i - 3:i + 1]
        end = sw[i + 2][0] if i + 2 < len(sw) else n        # the zone stays alive for two more swings
        if k1 == 1 and p3 > p1 and p4 < p2:                 # high, low, HIGHER high, LOWER low → sell when price returns to the first high
            level[t4:end], side[t4:end] = p1, -1
        elif k1 == -1 and p3 < p1 and p4 > p2:              # low, high, LOWER low, HIGHER high → buy when price returns to the first low
            level[t4:end], side[t4:end] = p1, 1
    dist = np.where(side != 0, (c - level) / np.where(a > 0, a, np.nan), 0.0)
    at = ((side != 0) & (np.abs(dist) < 0.5)).astype(float) * side
    return pd.DataFrame({"qm_side": side, "qm_dist": np.clip(np.nan_to_num(dist), -15, 15), "qm_at_level": at}, index=df.index)


@idea("candles_price_action_3", "three price-action candles: key reversal (new low then close above the last high), pin bar at a 10-candle extreme, railroad tracks (two big opposite candles)")
def _price_action(df, V):
    o, h, l, c = (df[x] for x in ("open", "high", "low", "close"))
    a, rng, body = _atr(df), (h - l).replace(0, np.nan), c - o
    P = {}
    P["key_reversal"] = ((l < l.shift(1)) & (c > h.shift(1))).astype(float) - ((h > h.shift(1)) & (c < l.shift(1))).astype(float)
    low_wick, up_wick = (np.minimum(o, c) - l) / rng, (h - np.maximum(o, c)) / rng
    P["pin_bar_extreme"] = (((low_wick > 0.66) & (l <= l.rolling(10).min()) & (rng > 0.8 * a)).astype(float)
                            - ((up_wick > 0.66) & (h >= h.rolling(10).max()) & (rng > 0.8 * a)).astype(float))
    big, alike = body.abs() > 0.8 * a, (body.abs() / body.shift(1).abs()).between(0.7, 1.4)
    P["railroad_tracks"] = ((body.shift(1) < 0) & big.shift(1) & (body > 0) & big & alike).astype(float) - ((body.shift(1) > 0) & big.shift(1) & (body < 0) & big & alike).astype(float)
    D = pd.DataFrame(P, index=df.index).rolling(3, min_periods=1).apply(lambda x: x[np.abs(x).argmax()], raw=True)
    D["pa_sum"] = D.sum(axis=1)
    return D.add_prefix("cdl3_")


@idea("macro_daily", "yesterday's US numbers: 10-year and 2-year interest rates, the REAL interest rate, the rate curve, the fear index (level and 1 / 5 / 20-day change)")
def _macro(df, V):
    from . import macro
    return macro.inputs(df.index, macro.SERIES)


@idea("three_drives", "three drives: three pushes to new highs (or lows), each smaller than the last: the move is running out of strength")
def _three_drives(df, V):
    c, a = df["close"].to_numpy(), _atr(df).to_numpy()
    n = len(df)
    sig, fade = np.zeros(n), np.zeros(n)
    sw = _swings(df)
    for i in range(4, len(sw)):
        (_, k1, p1), (_, _, q1), (_, _, p2), (_, _, q2), (t3, k3, p3) = sw[i - 4:i + 1]
        if k1 != k3:
            continue
        d1, d2 = (p2 - p1) * k3, (p3 - p2) * k3              # how far each new push went beyond the last one
        end = sw[i + 1][0] if i + 1 < len(sw) else n
        if d1 > 0 and d2 > 0 and (q2 - q1) * k3 > 0:         # three rising highs with rising lows between (mirror for lows)
            fade[t3:end] = np.clip(d2 / d1, 0, 3)
            if d2 < 0.8 * d1:
                sig[t3:min(end, t3 + 6)] = -k3               # third push weaker → expect a turn the other way
    return pd.DataFrame({"drives_signal": sig, "drives_fade": fade}, index=df.index)


@idea("candles_trap_2", "two 'trap' candles: hikkake (an inside candle, a false break one way, then a close the other way) and a failed outside candle")
def _traps(df, V):
    o, h, l, c = (df[x] for x in ("open", "high", "low", "close"))
    inside = (h.shift(2) < h.shift(3)) & (l.shift(2) > l.shift(3))                 # candle −2 sits inside candle −3
    fake_dn = inside & (l.shift(1) < l.shift(2)) & (h.shift(1) < h.shift(2))       # candle −1 breaks down out of it…
    fake_up = inside & (h.shift(1) > h.shift(2)) & (l.shift(1) > l.shift(2))
    hik = (fake_dn & (c > h.shift(2))).astype(float) - (fake_up & (c < l.shift(2))).astype(float)   # …and this candle closes back through the other side
    outside = (h.shift(1) > h.shift(2)) & (l.shift(1) < l.shift(2))
    up1, dn1 = c.shift(1) > o.shift(1), c.shift(1) < o.shift(1)
    fail = (outside & dn1 & (c > h.shift(1))).astype(float) - (outside & up1 & (c < l.shift(1))).astype(float)
    D = pd.DataFrame({"hikkake": hik, "failed_outside": fail}, index=df.index).rolling(3, min_periods=1).apply(lambda x: x[np.abs(x).argmax()], raw=True)
    D["trap_sum"] = D.sum(axis=1)
    return D.add_prefix("cdl4_")


@idea("divergence", "divergence: price makes a new high but RSI / MACD does not (the push is weaker than it looks), and the mirror for lows; checked at swing points")
def _divergence(df, V):
    c = df["close"]
    d = c.diff()
    rsi = (100 - 100 / (1 + d.clip(lower=0).ewm(alpha=1 / 14).mean() / (-d.clip(upper=0)).ewm(alpha=1 / 14).mean().replace(0, np.nan))).to_numpy()
    hist = ((c.ewm(span=12).mean() - c.ewm(span=26).mean()) / _atr(df)).to_numpy()
    n = len(df)
    out = {"div_rsi": np.zeros(n), "div_macd": np.zeros(n), "div_hidden": np.zeros(n)}
    sw = _swings(df)                                         # (candle where the swing is KNOWN, +1 high / −1 low, price)
    for i in range(2, len(sw)):
        (t1, k1, p1), (t3, k3, p3) = sw[i - 2], sw[i]
        if k1 != k3 or t3 - t1 > 60:
            continue
        a, b = max(t1 - 3, 0), max(t3 - 3, 0)                # the swing itself is 3 candles before it is known
        end = min(n, t3 + 6)
        newer = (p3 - p1) * k3 > 0                           # a higher high (or a lower low)
        for name, x in (("div_rsi", rsi), ("div_macd", hist)):
            if newer and (x[b] - x[a]) * k3 < 0:             # price went further, the indicator did not → expect a turn
                out[name][t3:end] = -k3
        if not newer and (rsi[b] - rsi[a]) * k3 > 0:         # hidden divergence: price held back, RSI went further → trend continues
            out["div_hidden"][t3:end] = -k3
    return pd.DataFrame(out, index=df.index)


@idea("candles_with_volume", "candle patterns WITH volume: the same candle signals, but counted stronger when the candle traded much more than usual and weaker when it was quiet")
def _candle_volume(df, V):
    if "volume" not in df or not (df["volume"] > 0).any():
        return pd.DataFrame(index=df.index)
    from .simple_model import pattern_inputs
    vol = df["volume"].astype(float)
    rel = (vol / vol.rolling(50, min_periods=10).mean().replace(0, np.nan)).clip(0, 5).fillna(1.0)
    body = (df["close"] - df["open"]) / _atr(df).replace(0, np.nan)
    sig = pattern_inputs(df, V)["cdl_sum"].reindex(df.index).fillna(0)
    D = pd.DataFrame({"sum_x_vol": sig * rel, "loud": sig * (rel >= 1.5), "quiet": sig * (rel <= 0.7), "body_x_vol": (body * rel).clip(-10, 10),
                      "rel_vol": rel}, index=df.index)
    return D.add_prefix("cdlv_").astype("float32")


@idea("news_uncertainty", "news: two daily indexes that count how many newspaper stories talk about economic uncertainty (US policy, and the stock market), yesterday's value and its change")
def _news_unc(df, V):
    from . import macro
    return macro.inputs(df.index, macro.NEWS)


@idea("regression_channel", "regression channel: the straight line that best fits the last 50 candles: how steep it is, how well price follows it, and where price sits inside the channel (top / bottom)")
def _channel(df, V, n: int = 50):
    c = df["close"]
    x = np.arange(n) - (n - 1) / 2
    sxx = (x ** 2).sum()
    mean = c.rolling(n).mean()
    slope = c.rolling(n).apply(lambda w: (w * x).sum() / sxx, raw=True)
    fit_now = mean + slope * (n - 1) / 2                     # the line's value at the newest candle
    sd = np.sqrt(((c.rolling(n).var(ddof=0)) - slope ** 2 * sxx / n).clip(lower=0)).replace(0, np.nan)
    a = _atr(df).replace(0, np.nan)
    pos = ((c - fit_now) / sd).clip(-4, 4)
    r2 = (slope ** 2 * sxx / n / c.rolling(n).var(ddof=0).replace(0, np.nan)).clip(0, 1)
    return pd.DataFrame({"ch_slope": (slope / a).clip(-2, 2), "ch_pos": pos, "ch_fit": r2, "ch_top": (pos > 2).astype(float) - (pos < -2).astype(float),
                         "ch_trend_pos": pos * r2}, index=df.index)


@idea("fib_pullback", "Fibonacci retracement: how far price has pulled back into the last swing move (38% / 50% / 62% are the classic turning zones)")
def _fib(df, V, k: int = 3):
    # Swings are taken one by one as they become KNOWN (k candles after they happen) and never corrected afterwards,
    # so a candle only ever sees swings that were already confirmed at that time.
    h, l, c, a = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy(), _atr(df).to_numpy()
    hi = (df["high"] == df["high"].rolling(2 * k + 1, center=True).max()).to_numpy()
    lo = (df["low"] == df["low"].rolling(2 * k + 1, center=True).min()).to_numpy()
    n = len(df)
    ret, way, zone = np.full(n, np.nan), np.zeros(n), np.zeros(n)
    last = {1: None, -1: None}                               # newest confirmed swing high / low
    p0 = p1 = None
    k1 = 0
    for t in range(2 * k, n):
        j = t - k                                            # the candle that can be confirmed as a swing at time t
        for kind, flag, px in ((1, hi[j], h[j]), (-1, lo[j], l[j])):
            if flag:
                last[kind] = px
                if last[-kind] is not None:
                    p0, p1, k1 = last[-kind], px, kind       # the newest leg: from the last opposite swing to this one
        if p0 is None:
            continue
        leg = (p1 - p0) * k1
        if leg <= 0 or not np.isfinite(a[t]) or leg < 2 * a[t]:
            continue
        r = (p1 - c[t]) * k1 / leg                           # 0 = at the end of the leg, 1 = all of it given back
        ret[t], way[t] = np.clip(r, -1, 2), k1
        zone[t] = k1 * (0.382 <= r <= 0.618)                 # in the classic zone → expect the leg's direction to resume
    return pd.DataFrame({"fib_back": ret, "fib_leg_way": way, "fib_zone": zone}, index=df.index)


@idea("candles_bigger", "the BIGGER candle: today's daily candle so far (body, where the close sits, wicks) and the shape of yesterday's daily candle (body, hammer / shooting star, engulfing)")
def _bigger(df, V):
    day = df.index.normalize()
    g = df.groupby(day)
    o, h, l, c = g["open"].transform("first"), g["high"].cummax(), g["low"].cummin(), df["close"]
    rng = (h - l).replace(0, np.nan)
    D = df.groupby(day).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"))
    dr = (D["high"] - D["low"]).replace(0, np.nan)
    body = (D["close"] - D["open"]) / dr
    up_w, lo_w = (D["high"] - D[["open", "close"]].max(axis=1)) / dr, (D[["open", "close"]].min(axis=1) - D["low"]) / dr
    eng = ((body > 0) & (D["close"] > D["open"].shift()) & (D["open"] < D["close"].shift()) & (body.shift() < 0)).astype(float) \
        - ((body < 0) & (D["close"] < D["open"].shift()) & (D["open"] > D["close"].shift()) & (body.shift() > 0)).astype(float)
    Y = pd.DataFrame({"y_body": body, "y_hammer": ((lo_w > 0.6) & (body.abs() < 0.3)).astype(float) - ((up_w > 0.6) & (body.abs() < 0.3)).astype(float),
                      "y_engulf": eng, "y_size": dr / dr.rolling(20, min_periods=5).mean()}).shift(1)      # yesterday's finished candle only
    out = pd.DataFrame({"d_body": (c - o) / rng, "d_close_pos": (c - l) / rng, "d_up_wick": (h - np.maximum(o, c)) / rng,
                        "d_lo_wick": (np.minimum(o, c) - l) / rng}, index=df.index)
    for k in Y:
        out[k] = Y[k].reindex(day).to_numpy()
    return out.add_prefix("big_").astype("float32")


@idea("news_tone", "news tone: every day, how positive or negative the world's news stories are about gold, the US central bank, inflation, bitcoin and war (yesterday's value and its change)")
def _news_tone(df, V):
    from . import macro
    return macro.tone_inputs(df.index)


@idea("expectations_daily", "what the market expects after the news: expected inflation (5 and 10 years), the broad US dollar, the oil price (yesterday's value and its change)")
def _expect(df, V):
    from . import macro
    return macro.inputs(df.index, macro.EXPECT)


@idea("volume_profile", "volume profile: the price where most trading happened in the last 100 candles (point of control) and the zone holding 70% of the volume: is price above, below or inside it")
def _vprofile(df, V, n: int = 100, bins: int = 24):
    if "volume" not in df or not (df["volume"] > 0).any():
        return pd.DataFrame(index=df.index)
    tp, vol, c, a = ((df["high"] + df["low"] + df["close"]) / 3).to_numpy(), df["volume"].to_numpy(float), df["close"].to_numpy(), _atr(df).to_numpy()
    N = len(df)
    poc, pos, width = np.full(N, np.nan), np.zeros(N), np.full(N, np.nan)
    for t in range(n, N):
        p, v = tp[t - n + 1:t + 1], vol[t - n + 1:t + 1]
        lo, hi = p.min(), p.max()
        if not hi > lo or not np.isfinite(a[t]) or a[t] <= 0:
            continue
        hist = np.bincount(np.minimum(((p - lo) / (hi - lo) * bins).astype(int), bins - 1), weights=v, minlength=bins)
        k = int(hist.argmax())
        i = j = k
        while hist[i:j + 1].sum() < 0.7 * hist.sum():        # grow the busiest zone until it holds 70% of the volume
            left, right = (hist[i - 1] if i > 0 else -1), (hist[j + 1] if j < bins - 1 else -1)
            if left >= right: i -= 1
            else: j += 1
        step = (hi - lo) / bins
        val, vah = lo + i * step, lo + (j + 1) * step
        poc[t] = (c[t] - (lo + (k + 0.5) * step)) / a[t]
        pos[t] = 1.0 if c[t] > vah else (-1.0 if c[t] < val else 0.0)
        width[t] = (vah - val) / a[t]
    return pd.DataFrame({"vp_poc_dist": np.clip(poc, -10, 10), "vp_side": pos, "vp_width": width}, index=df.index)


@idea("wick_pressure", "wick pressure: over the last 5 and 10 candles, how much longer the upper wicks are than the lower wicks (sellers pushing back) and how many long wicks point the same way")
def _wicks(df, V):
    o, h, l, c = (df[x] for x in ("open", "high", "low", "close"))
    a = _atr(df).replace(0, np.nan)
    up, dn = (h - np.maximum(o, c)) / a, (np.minimum(o, c) - l) / a
    long_up, long_dn = (up > 0.5).astype(float), (dn > 0.5).astype(float)
    D = pd.DataFrame(index=df.index)
    for n in (5, 10):
        D[f"wick_diff{n}"] = (dn.rolling(n).sum() - up.rolling(n).sum()).clip(-8, 8)       # + = buyers pushing back from below
        D[f"wick_count{n}"] = long_dn.rolling(n).sum() - long_up.rolling(n).sum()
    D["wick_same3"] = ((long_dn.rolling(3).sum() == 3).astype(float) - (long_up.rolling(3).sum() == 3).astype(float))
    return D


@idea("news_volume", "news attention: every day, what share of ALL the world's news is about gold, the US central bank, inflation, bitcoin and war (yesterday's value and its change)")
def _news_vol(df, V):
    from . import macro
    return macro.tone_inputs(df.index, "vol_")


@idea("ichimoku", "Ichimoku cloud: is price above or below the cloud, how thick the cloud is, and has the fast line crossed the slow line")
def _ichimoku(df, V):
    h, l, c = df["high"], df["low"], df["close"]
    a = _atr(df).replace(0, np.nan)
    mid = lambda n: (h.rolling(n).max() + l.rolling(n).min()) / 2
    fast, slow = mid(9), mid(26)
    span_a, span_b = ((fast + slow) / 2).shift(26), mid(52).shift(26)      # the cloud drawn at this candle was fixed 26 candles ago
    top, bot = np.maximum(span_a, span_b), np.minimum(span_a, span_b)
    side = (c > top).astype(float) - (c < bot).astype(float)
    cross = np.sign(fast - slow)
    return pd.DataFrame({"ichi_side": side, "ichi_dist": ((c - (top + bot) / 2) / a).clip(-15, 15), "ichi_thick": ((top - bot) / a).clip(0, 15),
                         "ichi_cross": cross, "ichi_cross_new": (cross != cross.shift(1)).rolling(5).max() * cross,
                         "ichi_cloud_up": np.sign(span_a - span_b), "ichi_agree": side * cross}, index=df.index)


@idea("candles_exhaustion", "exhaustion candles: after a run of 3 or more candles one way, a climax candle (the biggest range and volume in 20 candles) or a long-legged doji: the move may be spent")
def _exhaustion(df, V):
    o, h, l, c = (df[x] for x in ("open", "high", "low", "close"))
    rng = (h - l)
    way = np.sign(c - o)
    run = way.groupby((way != way.shift()).cumsum()).cumcount() + 1          # how many candles in a row the same way
    prev_run, prev_way = run.shift(1), way.shift(1)
    big = rng >= rng.rolling(20).max()
    loud = (df["volume"] >= df["volume"].rolling(20).max()) if "volume" in df and (df["volume"] > 0).any() else big
    climax = (big & loud & (run >= 3)).astype(float) * -way                 # a climax in the run's direction → expect the other way
    body = (c - o).abs() / rng.replace(0, np.nan)
    wicks = (np.minimum(h - np.maximum(o, c), np.minimum(o, c) - l) / rng.replace(0, np.nan))
    doji = ((body < 0.1) & (wicks > 0.3) & (prev_run >= 3) & (rng > rng.rolling(20).mean())).astype(float) * -prev_way
    D = pd.DataFrame({"climax": climax, "legged_doji": doji}, index=df.index).rolling(3, min_periods=1).apply(lambda x: x[np.abs(x).argmax()], raw=True)
    D["run_len"] = (run * way).clip(-8, 8)
    return D.add_prefix("cdl5_")


@idea("wiki_attention", "public attention: how many people read the Wikipedia pages on gold, bitcoin, inflation, the US central bank, recession, interest rates and stock market crashes (two days ago and its change)")
def _wiki(df, V):
    from . import macro
    return macro.wiki_inputs(df.index)


@idea("renko_bricks", "Renko bricks: a chart that ignores time and only draws a brick when price has moved a set distance: which way the last brick went, how many bricks in a row, and how long since the last one")
def _renko(df, V, k: float = 1.0):
    c = np.log(df["close"].to_numpy(float))
    size = (k * (_atr(df) / df["close"]).rolling(100, min_periods=20).median().shift(1)).to_numpy(float)   # brick size, fixed BEFORE the candle
    n = len(c)
    way, run, since, since_turn, off = (np.zeros(n) for _ in range(5))
    anchor, d, r, last, turn = np.nan, 0, 0, 0, 0
    for i in range(n):
        b = size[i]
        if not (b > 0):
            continue
        if anchor != anchor:
            anchor, last, turn = c[i], i, i
        diff = c[i] - anchor
        m, s = int(abs(diff) // b), (1 if diff > 0 else -1)
        if m >= (1 if (d == 0 or s == d) else 2):            # a turn needs two bricks, as on a real Renko chart
            if s != d:
                r, turn = (m if d == 0 else m - 1), i
            else:
                r += m
            d, last = s, i
            anchor += s * m * b
        way[i], run[i], since[i], since_turn[i], off[i] = d, d * min(r, 10), min(i - last, 50), min(i - turn, 200), (c[i] - anchor) / b
    return pd.DataFrame({"renko_way": way, "renko_run": run, "renko_quiet": since, "renko_since_turn": since_turn, "renko_off": off}, index=df.index)


@idea("candles_three_bar_4", "four three-candle patterns: three inside up / down and three outside up / down (a reversal candle that the next candle confirms), advance block and stalled pattern (three candles one way, but each weaker: the run is tiring)")
def _three_bar(df, V):
    o, h, l, c = (df[x] for x in ("open", "high", "low", "close"))
    body, way = (c - o).abs(), np.sign(c - o)
    avg = body.rolling(20).mean().shift(1)
    top, bot = np.maximum(o, c), np.minimum(o, c)
    up_w, dn_w = h - top, bot - l
    b1, b2, w1, w2 = body.shift(2), body.shift(1), way.shift(2), way.shift(1)
    inside = (b1 > avg) & (w2 == -w1) & (top.shift(1) <= top.shift(2)) & (bot.shift(1) >= bot.shift(2))      # candle 2 sits inside candle 1
    outside = (w2 == -w1) & (top.shift(1) >= top.shift(2)) & (bot.shift(1) <= bot.shift(2)) & (b2 > b1)      # candle 2 swallows candle 1
    three_in = (inside & (way == w2) & (((w2 > 0) & (c > top.shift(2))) | ((w2 < 0) & (c < bot.shift(2))))).astype(float) * w2
    three_out = (outside & (way == w2) & (((w2 > 0) & (c > c.shift(1))) | ((w2 < 0) & (c < c.shift(1))))).astype(float) * w2
    same = (way == w2) & (w2 == w1) & (way != 0) & (((way > 0) & (c > c.shift(1)) & (c.shift(1) > c.shift(2))) | ((way < 0) & (c < c.shift(1)) & (c.shift(1) < c.shift(2))))
    against = up_w.where(way > 0, dn_w)                                                                      # the wick on the side the run is going
    block = (same & (body < b2) & (b2 < b1) & (against > against.shift(1)) & (against.shift(1) > against.shift(2))).astype(float) * -way
    stalled = (same & (b1 > avg) & (b2 > avg) & (body < 0.5 * avg)).astype(float) * -way
    D = pd.DataFrame({"three_inside": three_in, "three_outside": three_out, "advance_block": block, "stalled": stalled}, index=df.index).fillna(0.0)
    D = D.rolling(3, min_periods=1).apply(lambda x: x[np.abs(x).argmax()], raw=True)
    D["sum"] = D.sum(axis=1)
    return D.add_prefix("cdl6_")


@idea("fed_decision", "news: what the US central bank actually DID at its last meeting (raised, cut or held the interest rate), which way it has been going over the last 8 meetings, and how many meetings since it last changed")
def _fed_decision(df, V):
    from . import macro
    if not macro.PATH.exists():
        return pd.DataFrame(index=df.index)
    D = pd.read_parquet(macro.PATH)
    if "DFEDTARU" not in D.columns or D["DFEDTARU"].notna().sum() < 100:
        return pd.DataFrame(index=df.index)
    r = D["DFEDTARU"].dropna()
    days = pd.DatetimeIndex(FOMC)
    pos = r.index.searchsorted(days, side="right")           # the new rate starts the day AFTER the meeting; it is announced at 2 pm on the meeting day
    known = pos < len(r)
    rate = np.where(known, r.to_numpy()[np.clip(pos, 0, len(r) - 1)], np.nan)
    chg = np.r_[0.0, np.diff(rate)] / 0.25                   # in quarter-points; also holds any emergency move since the meeting before
    chg[~np.isfinite(chg)] = 0.0
    cyc = pd.Series(chg).rolling(8, min_periods=1).sum().to_numpy()
    quiet, q = np.zeros(len(chg)), 0
    for i, x in enumerate(chg):
        q = 0 if x != 0 else q + 1
        quiet[i] = q
    t = df.index
    end = t + ((t[1] - t[0]) if len(t) > 1 else pd.Timedelta(hours=1))
    ev = _news_times()["fed"]
    ev = ev.tz_convert(t.tz) if t.tz is not None else ev.tz_localize(None)
    k = ev.searchsorted(end, side="left") - 1                # the last meeting announced BEFORE this candle closed
    ok = (k >= 0) & known[np.clip(k, 0, len(ev) - 1)]
    kk = np.clip(k, 0, len(ev) - 1)
    ago = np.array([(e - ev[i]).total_seconds() / 3600 for i, e in zip(kk, end)])
    last = np.where(ok, chg[kk], 0.0)
    return pd.DataFrame({"fed_last": np.clip(last, -4, 4), "fed_cycle": np.where(ok, np.clip(cyc[kk], -12, 12), 0.0),
                         "fed_quiet": np.where(ok, np.clip(quiet[kk], 0, 16), 0.0), "fed_fresh": np.where(ok & (ago <= 24), np.sign(last), 0.0),
                         "fed_fresh_hold": (ok & (ago <= 24) & (last == 0)).astype(float)}, index=t)


@idea("volatility_contraction", "volatility contraction pattern: after a run-up, each pull-back is smaller than the one before and volume dries up, with price resting near the top of its range (a coiled spring)")
def _vcp(df, V, n: int = 8):
    h, l, c = df["high"], df["low"], df["close"]
    a = _atr(df).replace(0, np.nan)
    rng = lambda k: (h.rolling(n).max() - l.rolling(n).min()).shift(k * n)       # the size of three blocks of n candles: now, before, before that
    r1, r2, r3 = rng(0), rng(1), rng(2)
    hi, lo = h.rolling(3 * n).max(), l.rolling(3 * n).min()
    pos = ((c - lo) / (hi - lo).replace(0, np.nan)).clip(0, 1)
    before = ((c.shift(3 * n) - c.shift(9 * n)) / a).clip(-30, 30)               # the move that came before the squeeze
    tight = ((r1 < r2) & (r2 < r3)).astype(float)
    out = {"vcp_r12": (r1 / r2.replace(0, np.nan)).clip(0, 4), "vcp_r23": (r2 / r3.replace(0, np.nan)).clip(0, 4), "vcp_tight": tight, "vcp_pos": pos,
           "vcp_before": before, "vcp_setup": tight * np.sign(before) * np.where(before > 0, pos, 1 - pos)}
    if "volume" in df and (df["volume"] > 0).any():
        v = df["volume"]
        out["vcp_dry"] = (v.rolling(n).mean() / v.rolling(3 * n).mean().shift(n).replace(0, np.nan)).clip(0, 4)
    return pd.DataFrame(out, index=df.index)


@idea("candles_failed", "FAILED candle patterns: a bullish engulfing or hammer whose low is broken within 3 candles (buyers were trapped: bearish), a bearish engulfing or shooting star whose high is broken (bullish), and the same patterns when they are confirmed")
def _failed(df, V):
    o, h, l, c = (df[x] for x in ("open", "high", "low", "close"))
    body, way = (c - o).abs(), np.sign(c - o)
    top, bot = np.maximum(o, c), np.minimum(o, c)
    up_w, dn_w = h - top, bot - l
    eng = (way == -way.shift(1)) & (way != 0) & (top >= top.shift(1)) & (bot <= bot.shift(1)) & (body > body.shift(1))
    fall, rise = c.shift(1) < c.shift(4), c.shift(1) > c.shift(4)
    bull = (eng & (way > 0)) | ((dn_w >= 2 * body) & (up_w <= body) & (body > 0) & fall)          # bullish engulfing or hammer
    bear = (eng & (way < 0)) | ((up_w >= 2 * body) & (dn_w <= body) & (body > 0) & rise)          # bearish engulfing or shooting star
    lowp, highp = np.minimum(l, l.shift(1)), np.maximum(h, h.shift(1))
    failed, worked = pd.Series(0.0, index=df.index), pd.Series(0.0, index=df.index)
    for k in (1, 2, 3):                                      # the pattern was k candles ago; this candle breaks it or confirms it for the first time
        first_dn = (c < lowp.shift(k)) & ((c.shift(1) >= lowp.shift(k)) if k > 1 else True)
        first_up = (c > highp.shift(k)) & ((c.shift(1) <= highp.shift(k)) if k > 1 else True)
        failed = failed - (bull.shift(k, fill_value=False) & first_dn).astype(float) + (bear.shift(k, fill_value=False) & first_up).astype(float)
        worked = worked + (bull.shift(k, fill_value=False) & first_up).astype(float) - (bear.shift(k, fill_value=False) & first_dn).astype(float)
    D = pd.DataFrame({"failed": failed.clip(-1, 1), "worked": worked.clip(-1, 1)}, index=df.index)
    D = D.rolling(3, min_periods=1).apply(lambda x: x[np.abs(x).argmax()], raw=True)
    return D.add_prefix("cdl7_")


@idea("fed_words", "news: the WORDS of the US central bank's statement at its last meeting: how tight or easy the wording is, how that changed from the meeting before, how much of the text was rewritten, and whether anyone voted against")
def _fed_words(df, V):
    from . import macro
    if not macro.WORDS_PATH.exists():
        return pd.DataFrame(index=df.index)
    W = pd.read_parquet(macro.WORDS_PATH).drop(columns="text")
    W = W.reindex(pd.DatetimeIndex(FOMC))
    tone, chg, against = W["tone"].to_numpy(float), W["change"].to_numpy(float), W["against"].to_numpy(float)
    have = np.isfinite(tone)
    if have.sum() < 20:
        return pd.DataFrame(index=df.index)
    prev = pd.Series(tone).ffill().shift(1).to_numpy()
    step = np.where(have & np.isfinite(prev), tone - prev, 0.0)
    past = pd.Series(tone).ffill()
    rel = ((past - past.rolling(16, min_periods=4).mean()) / past.rolling(16, min_periods=4).std().replace(0, np.nan)).to_numpy()   # against the last 2 years of meetings
    t = df.index
    end = t + ((t[1] - t[0]) if len(t) > 1 else pd.Timedelta(hours=1))
    ev = _news_times()["fed"]
    ev = ev.tz_convert(t.tz) if t.tz is not None else ev.tz_localize(None)
    k = ev.searchsorted(end, side="left") - 1                # the last statement published BEFORE this candle closed
    kk = np.clip(k, 0, len(ev) - 1)
    ok = (k >= 0) & have[kk]
    ago = np.array([(e - ev[i]).total_seconds() / 3600 for i, e in zip(kk, end)])
    z = lambda x: np.where(ok, np.nan_to_num(x[kk]), 0.0)
    return pd.DataFrame({"fedw_tone": np.clip(z(rel), -4, 4), "fedw_step": np.clip(z(step), -3, 3), "fedw_rewrite": np.clip(z(chg), 0, 1),
                         "fedw_against": z(against), "fedw_fresh_step": np.where(ok & (ago <= 24), np.clip(np.nan_to_num(step[kk]), -3, 3), 0.0)}, index=t)


@idea("gold_cousins", "markets that move with gold, yesterday's close: silver, gold-mining shares, copper, the gold fund GLD (price and how much traded) and the gold fear index: where each stands and its change over 1, 5 and 20 days")
def _cousins(df, V):
    from . import macro
    return macro.inputs(df.index, list(macro.COUSINS) + ["goldfund_traded"], macro.COUSINS_PATH)


@idea("v_reversal", "V-shaped turn: a sharp fall straight into a sharp recovery (or a sharp rise into a sharp fall), with the low (or high) in the middle of the last 12 or 24 candles: how big each side was and how much has been won back")
def _v_turn(df, V):
    h, l, c = df["high"], df["low"], df["close"]
    a = _atr(df).replace(0, np.nan)
    out = {}
    for n in (12, 24):
        lo, hi = l.rolling(n).min(), h.rolling(n).max()
        lo_at = l.rolling(n).apply(np.argmin, raw=True)      # where in the window the low / high sits (0 = oldest candle)
        hi_at = h.rolling(n).apply(np.argmax, raw=True)
        start = c.shift(n - 1)
        down, up_back = (start - lo) / a, (c - lo) / a       # V bottom: the fall, then the recovery
        up, down_back = (hi - start) / a, (hi - c) / a       # V top: the rise, then the fall
        mid_lo = ((lo_at >= n * 0.3) & (lo_at <= n * 0.7)).astype(float)
        mid_hi = ((hi_at >= n * 0.3) & (hi_at <= n * 0.7)).astype(float)
        out[f"v{n}_bottom"] = (np.minimum(down, up_back).clip(0, 10) * mid_lo)
        out[f"v{n}_top"] = (np.minimum(up, down_back).clip(0, 10) * mid_hi)
        out[f"v{n}_won_back"] = (up_back / down.replace(0, np.nan)).clip(0, 3).fillna(0) * mid_lo - (down_back / up.replace(0, np.nan)).clip(0, 3).fillna(0) * mid_hi
    return pd.DataFrame(out, index=df.index)


@idea("candles_outside_bar", "outside bars: a candle whose high is higher AND low is lower than the candle before (it swallows the whole range), which way it closed, an outside bar right after an inside bar, and two outside bars in a row")
def _outside(df, V):
    o, h, l, c = (df[x] for x in ("open", "high", "low", "close"))
    rng = (h - l).replace(0, np.nan)
    out_bar = (h > h.shift(1)) & (l < l.shift(1))
    in_bar = (h <= h.shift(1)) & (l >= l.shift(1))
    place = ((c - l) / rng).fillna(0.5)                      # where the close sits in the candle: 1 = at the top
    way = (place >= 0.75).astype(float) - (place <= 0.25).astype(float)
    D = pd.DataFrame({"outside": out_bar.astype(float) * way, "inside_outside": (out_bar & in_bar.shift(1, fill_value=False)).astype(float) * way,
                      "double_outside": (out_bar & out_bar.shift(1, fill_value=False)).astype(float) * way}, index=df.index)
    D = D.rolling(3, min_periods=1).apply(lambda x: x[np.abs(x).argmax()], raw=True)
    D["size"] = (out_bar.astype(float) * (rng / rng.rolling(20).mean().shift(1))).clip(0, 5).fillna(0)
    return D.add_prefix("cdl8_")


@idea("fed_surprise", "news: how SURPRISED the market was by the last US rate decision, measured by the jump in the 2-year interest rate on the decision day (a big jump = the market did not expect it), and the sum over the last 4 meetings")
def _fed_surprise(df, V):
    from . import macro
    if not macro.PATH.exists():
        return pd.DataFrame(index=df.index)
    D = pd.read_parquet(macro.PATH)
    if "DGS2" not in D.columns:
        return pd.DataFrame(index=df.index)
    y = D["DGS2"].dropna()
    d = y.diff()
    z = (d / d.rolling(60, min_periods=20).std().shift(1)).clip(-8, 8)      # the day's move in units of a normal day
    meet = pd.DatetimeIndex(FOMC).intersection(z.dropna().index)
    if len(meet) < 20:
        return pd.DataFrame(index=df.index)
    s = z.loc[meet].to_numpy()
    sum4 = pd.Series(s).rolling(4, min_periods=1).sum().to_numpy()
    t = df.index
    day = (t.tz_convert("UTC").tz_localize(None) if t.tz is not None else t).normalize()
    k = meet.searchsorted(day, side="left") - 1              # the last decision day BEFORE this candle's day (the closing rate is known by then)
    ok, kk = k >= 0, np.clip(k, 0, len(meet) - 1)
    ago = (day - meet[kk]).days
    last = np.where(ok, s[kk], 0.0)
    return pd.DataFrame({"fs_last": last, "fs_size": np.abs(last), "fs_sum4": np.where(ok, sum4[kk], 0.0), "fs_fresh": np.where(ok & (ago <= 3), last, 0.0),
                         "fs_days": np.where(ok, np.clip(ago, 0, 60), 60)}, index=t)


@idea("darvas_box", "Darvas box: after a new high that holds for 3 candles and then a low that holds for 3 candles, price is 'in a box': where it sits in the box, how tall and old the box is, and a close out of the top or the bottom")
def _darvas(df, V):
    h, l, c = (df[x].to_numpy(float) for x in ("high", "low", "close"))
    a = _atr(df).replace(0, np.nan).to_numpy(float)
    n = len(c)
    inbox, pos, tall, age_o, brk = (np.zeros(n) for _ in range(5))
    state, cand, cnt, top, bot, age = 0, h[0] if n else 0.0, 0, np.nan, np.nan, 0
    for i in range(1, n):
        if state == 0:                                       # looking for a high that holds
            if h[i] > cand:
                cand, cnt = h[i], 0
            else:
                cnt += 1
            if cnt >= 3:
                top, state, cand, cnt = cand, 1, l[i], 0
        elif state == 1:                                     # looking for a low that holds
            if h[i] > top:
                state, cand, cnt = 0, h[i], 0
            elif l[i] < cand:
                cand, cnt = l[i], 0
            else:
                cnt += 1
            if state == 1 and cnt >= 3:
                bot, state, age = cand, 2, 0
        else:                                                # in the box
            age += 1
            if c[i] > top or c[i] < bot:
                brk[i] = 1.0 if c[i] > top else -1.0
                state, cand, cnt = 0, h[i], 0
            elif top > bot:
                inbox[i], pos[i], age_o[i] = 1.0, (c[i] - bot) / (top - bot), min(age, 100)
                tall[i] = min((top - bot) / a[i], 20) if a[i] == a[i] else 0.0
    out = pd.DataFrame({"box_in": inbox, "box_pos": pos, "box_tall": tall, "box_age": age_o, "box_break": brk}, index=df.index)
    out["box_break"] = out["box_break"].rolling(3, min_periods=1).apply(lambda x: x[np.abs(x).argmax()], raw=True)
    return out


@idea("three_line_break", "three-line break (a Japanese chart built from closes only): a new line is drawn only when the close passes the last line, and the direction flips only when the close passes the last THREE lines: direction, lines in a row, time since the flip, room to the flip level")
def _three_line(df, V):
    c = df["close"].to_numpy(float)
    a = _atr(df).replace(0, np.nan).to_numpy(float)
    n = len(c)
    way, run_o, since_line, since_flip, room = (np.zeros(n) for _ in range(5))
    lines, d, run, last, flip = [(c[0], c[0])] if n else [], 0, 0, 0, 0
    for i in range(1, n):
        lo_last, hi_last = lines[-1]
        lo3, hi3 = min(x[0] for x in lines), max(x[1] for x in lines)
        if d >= 0 and c[i] > hi_last:
            lines.append((hi_last, c[i])); run, d, last = (run + 1 if d == 1 else 1), 1, i
        elif d <= 0 and c[i] < lo_last:
            lines.append((c[i], lo_last)); run, d, last = (run + 1 if d == -1 else 1), -1, i
        elif d == 1 and c[i] < lo3:
            lines.append((c[i], lo_last)); run, d, last, flip = 1, -1, i, i
        elif d == -1 and c[i] > hi3:
            lines.append((hi_last, c[i])); run, d, last, flip = 1, 1, i, i
        lines = lines[-3:]
        lo3, hi3 = min(x[0] for x in lines), max(x[1] for x in lines)
        way[i], run_o[i], since_line[i], since_flip[i] = d, d * min(run, 10), min(i - last, 50), min(i - flip, 200)
        if a[i] == a[i] and d != 0:
            room[i] = min(((c[i] - lo3) if d == 1 else (hi3 - c[i])) / a[i], 20)
    return pd.DataFrame({"tlb_way": way, "tlb_run": run_o, "tlb_quiet": since_line, "tlb_since_flip": since_flip, "tlb_room": room}, index=df.index)


@idea("fed_expected", "news: what the market EXPECTS the US central bank to do: the interest rate that Fed funds futures are pricing, the 3-month US bill rate, and the gap between them (rises or cuts expected), each with its change over 1, 5 and 20 days")
def _fed_expected(df, V):
    from . import macro
    return macro.inputs(df.index, ["expected_rate", "bill3m", "expected_gap"], macro.EXPECTED_PATH)


@idea("week_open", "the week's open: the gap between Friday's close and the new week's first price (gold and forex close for the weekend), whether that gap has been filled yet, and how far price has moved since the week opened")
def _week_open(df, V):
    o, h, l, c = (df[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    a = _atr(df).replace(0, np.nan).to_numpy(float)
    t = df.index
    utc = t.tz_convert("UTC").tz_localize(None) if t.tz is not None else t
    wk = np.asarray(utc.to_period("W-SUN").start_time.asi8)   # weeks run Monday to Sunday
    hole = np.r_[0.0, (utc[1:] - utc[:-1]).total_seconds() / 3600.0]      # hours between this candle's start and the one before
    n = len(c)
    gap, filled, since, moved = (np.zeros(n) for _ in range(4))
    w_open, ref, g, f, start = np.nan, np.nan, 0.0, 1.0, 0
    for i in range(n):
        if i == 0 or wk[i] != wk[i - 1]:                     # first candle of a new week
            w_open, start = o[i], i
            ref = c[i - 1] if i > 0 else np.nan              # last week's final close
            g = (o[i] - ref) / a[i] if (i > 0 and hole[i] > 24 and a[i] == a[i]) else 0.0     # a real gap only after a closed weekend
            f = 0.0 if g != 0 else 1.0
        if f == 0.0 and ref == ref and l[i] <= ref <= h[i]:
            f = 1.0
        gap[i], filled[i], since[i] = np.clip(g, -10, 10), f, min(i - start, 200)
        moved[i] = np.clip((c[i] - w_open) / a[i], -30, 30) if a[i] == a[i] else 0.0
    return pd.DataFrame({"wk_gap": gap, "wk_gap_open": gap * (1 - filled), "wk_candles": since, "wk_moved": moved}, index=df.index)


@idea("candles_tower", "tower tops and bottoms: a tall candle, then 1 to 3 small candles, then a tall candle the other way (the move stalls and turns), and railroad tracks: two tall opposite candles side by side")
def _tower(df, V):
    o, c = df["open"], df["close"]
    body, way = (c - o).abs(), np.sign(c - o)
    avg = body.rolling(20).mean().shift(1)
    tall, small = body > 1.5 * avg, body < 0.6 * avg
    rail = (tall & tall.shift(1, fill_value=False) & (way == -way.shift(1)) & ((body / body.shift(1)).between(0.7, 1.4))).astype(float) * way
    tower = pd.Series(0.0, index=df.index)
    for k in (1, 2, 3):                                      # k small candles between the two tall ones
        mid = small.shift(1, fill_value=False)
        for j in range(2, k + 1):
            mid = mid & small.shift(j, fill_value=False)
        hit = tall & tall.shift(k + 1, fill_value=False) & mid & (way == -way.shift(k + 1)) & (way != 0)
        tower = tower.where(~hit | (tower != 0), way)
    D = pd.DataFrame({"railroad": rail, "tower": tower}, index=df.index).fillna(0.0)
    D = D.rolling(3, min_periods=1).apply(lambda x: x[np.abs(x).argmax()], raw=True)
    return D.add_prefix("cdl9_")


@idea("gold_clock", "scheduled times that matter for gold: the two daily London gold price auctions (10:30 am and 3 pm London), the New York gold futures session, the weekly US jobless numbers (Thursday 8:30 am New York), the monthly options day and the last days of the month")
def _gold_clock(df, V):
    t = df.index
    utc = t.tz_convert("UTC") if t.tz is not None else t.tz_localize("UTC")
    dur = int(((t[1] - t[0]) if len(t) > 1 else pd.Timedelta(hours=1)).total_seconds() // 60)
    lon, ny = utc.tz_convert("Europe/London"), utc.tz_convert("America/New_York")
    lon_m, ny_m = np.asarray(lon.hour * 60 + lon.minute), np.asarray(ny.hour * 60 + ny.minute)
    holds = lambda start, at: (((at - start) % 1440) < dur).astype(float)          # the clock time falls inside this candle
    to = lambda start, at: np.minimum(((at - (start + dur)) % 1440) / 60.0, 24.0)  # hours from the candle's close to the next such time
    end_ny = (utc + pd.Timedelta(minutes=dur)).tz_convert("America/New_York")
    day = pd.DatetimeIndex(end_ny.tz_localize(None).normalize())
    left = np.asarray(np.busday_count(day.values.astype("datetime64[D]"), (day + pd.offsets.MonthEnd(0) + pd.Timedelta(days=1)).values.astype("datetime64[D]")))
    third_fri = np.asarray((day.weekday == 4) & (day.day >= 15) & (day.day <= 21))
    return pd.DataFrame({"gc_am_fix": holds(lon_m, 630), "gc_pm_fix": holds(lon_m, 900), "gc_to_pm_fix": to(lon_m, 900), "gc_after_pm_fix": np.minimum(((lon_m + dur - 900) % 1440) / 60.0, 24.0),
                         "gc_comex": ((ny_m >= 500) & (ny_m < 810) & (ny.weekday < 5)).astype(float), "gc_claims": holds(ny_m, 510) * np.asarray(ny.weekday == 3),
                         "gc_options_day": third_fri.astype(float), "gc_month_end": (left <= 2).astype(float), "gc_days_left": np.clip(left, 0, 23)}, index=t)


@idea("week_month_levels", "bigger levels: distance to LAST WEEK's high, low and close and to LAST MONTH's high and low, where price sits inside last week's range, and whether this week has already broken last week's high or low")
def _big_levels(df, V):
    h, l, c = df["high"], df["low"], df["close"]
    a = _atr(df).replace(0, np.nan)
    t = df.index
    naive = t.tz_convert("UTC").tz_localize(None) if t.tz is not None else t
    out = {}
    for tag, key in (("wk", naive.to_period("W-SUN")), ("mo", naive.to_period("M"))):
        key = np.asarray(key.astype(str))
        g = pd.DataFrame({"h": h.to_numpy(), "l": l.to_numpy(), "c": c.to_numpy()}).groupby(key, sort=False).agg(h=("h", "max"), l=("l", "min"), c=("c", "last"))
        prev = g.shift(1).reindex(key)                      # the week (month) BEFORE the one this candle is in: finished and known
        ph, pl, pc = (pd.Series(prev[x].to_numpy(), index=t) for x in ("h", "l", "c"))
        out[f"{tag}_to_high"] = ((ph - c) / a).clip(-30, 30)
        out[f"{tag}_to_low"] = ((c - pl) / a).clip(-30, 30)
        if tag == "wk":
            out["wk_to_close"] = ((c - pc) / a).clip(-30, 30)
            out["wk_place"] = ((c - pl) / (ph - pl).replace(0, np.nan)).clip(-1, 2)
            so_far_h = h.groupby(key).cummax()
            so_far_l = l.groupby(key).cummin()
            out["wk_broke"] = (so_far_h > ph).astype(float) - (so_far_l < pl).astype(float)
    return pd.DataFrame(out, index=t).fillna(0.0)


@idea("candles_wide_range", "wide-range candles (the opposite of the quiet NR7 candle): the widest candle of the last 7, how unusual the candle's size is against the last 100, which way it closed, and whether the next candle followed through")
def _wide(df, V):
    o, h, l, c = (df[x] for x in ("open", "high", "low", "close"))
    rng, body, way = (h - l), (c - o).abs(), np.sign(c - o)
    wr7 = (rng >= rng.rolling(7).max()).astype(float) * way
    rank = rng.rolling(100).rank(pct=True)                   # 1.0 = the biggest candle of the last 100
    body_rank = body.rolling(100).rank(pct=True)
    big = (rank >= 0.95)
    follow = (big.shift(1, fill_value=False) & (way == way.shift(1)) & (way != 0)).astype(float) * way
    reject = (big.shift(1, fill_value=False) & (way == -way.shift(1)) & (way != 0)).astype(float) * way
    D = pd.DataFrame({"wr7": wr7, "follow": follow, "reject": reject}, index=df.index).fillna(0.0)
    D = D.rolling(3, min_periods=1).apply(lambda x: x[np.abs(x).argmax()], raw=True)
    D["rank"] = (rank * way).fillna(0.0)
    D["body_rank"] = (body_rank * way).fillna(0.0)
    return D.add_prefix("cdl10_")


@idea("fed_minutes", "scheduled news: the day the US central bank publishes the detailed notes of its last meeting (2 pm New York, about three weeks after each meeting): hours until the next one, hours since the last one, and the move since it")
def _fed_minutes(df, V):
    from . import macro
    if not macro.MINUTES_PATH.exists():
        return pd.DataFrame(index=df.index)
    days = pd.read_parquet(macro.MINUTES_PATH)["day"]
    known = set(pd.DatetimeIndex(days).strftime("%Y-%m-%d"))
    plan = {(pd.Timestamp(d) + pd.Timedelta(days=21)).strftime("%Y-%m-%d") for d in FOMC}       # the usual plan: three weeks after the meeting
    near = lambda d: any((pd.Timestamp(d) + pd.Timedelta(days=k)).strftime("%Y-%m-%d") in known for k in range(-10, 11))
    alld = sorted(known | {d for d in plan if not near(d)})                                        # real dates, and the plan where no real date is listed yet
    ev = pd.DatetimeIndex([pd.Timestamp(f"{d} 14:00", tz="America/New_York") for d in alld]).tz_convert("UTC")
    t, c, a = df.index, df["close"], _atr(df).replace(0, np.nan)
    end = t + ((t[1] - t[0]) if len(t) > 1 else pd.Timedelta(hours=1))
    ev = ev.tz_convert(t.tz) if t.tz is not None else ev.tz_localize(None)
    nxt = ev.searchsorted(end, side="left")
    to = np.array([(ev[i] - e).total_seconds() / 3600 if i < len(ev) else 999 for i, e in zip(nxt, end)])
    since = np.array([(e - ev[i - 1]).total_seconds() / 3600 if i > 0 else 999 for i, e in zip(nxt, end)])
    last = pd.Series(nxt, index=t)
    ref = c.shift(1).where(last != last.shift(1)).groupby(last).transform("first")                 # the price just before the notes came out
    return pd.DataFrame({"min_in": np.clip(to, 0, 96), "min_ago": np.clip(since, 0, 96),
                         "min_move": ((c - ref) / a).where(since <= 24, 0.0).fillna(0.0).clip(-15, 15)}, index=t)


@idea("heikin_ashi", "Heikin-Ashi (smoothed candles): the colour of the smoothed candle, how many in a row have the same colour, strong-trend candles with no wick against the move, and the candle where the colour flips")
def _heikin(df, V):
    o, h, l, c = (df[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    a = _atr(df).replace(0, np.nan).to_numpy(float)
    hc = (o + h + l + c) / 4
    n = len(c)
    ho = np.empty(n)
    ho[0] = (o[0] + c[0]) / 2
    for i in range(1, n):
        ho[i] = (ho[i - 1] + hc[i - 1]) / 2                  # each smoothed open is built only from earlier candles
    hh, hl = np.maximum.reduce([h, ho, hc]), np.minimum.reduce([l, ho, hc])
    way = np.sign(hc - ho)
    run = np.zeros(n)
    for i in range(n):
        run[i] = way[i] if (i == 0 or way[i] != way[i - 1]) else run[i - 1] + way[i]
    rng = np.where(hh - hl > 0, hh - hl, np.nan)
    strong = ((way > 0) & ((ho - hl) < 0.02 * rng)).astype(float) - ((way < 0) & ((hh - ho) < 0.02 * rng)).astype(float)
    flip = np.r_[0.0, (way[1:] != way[:-1]) * way[1:]]
    doji = (np.abs(hc - ho) < 0.1 * rng).astype(float)
    D = pd.DataFrame({"ha_way": way, "ha_run": np.clip(run, -30, 30), "ha_strong": strong, "ha_flip": flip, "ha_doji": doji,
                      "ha_body": np.clip((hc - ho) / a, -5, 5), "ha_gap": np.clip((c - hc) / a, -5, 5)}, index=df.index)
    D["ha_strong_run"] = D["ha_strong"].rolling(5, min_periods=1).sum()
    return D.fillna(0.0)


@idea("candles_marubozu", "marubozu candles (all body, no wick): a full marubozu, one that opens at its extreme, one that closes at its extreme, and a marubozu that breaks the last 20 candles' high or low")
def _marubozu(df, V):
    o, h, l, c = (df[x] for x in ("open", "high", "low", "close"))
    rng, body, way = (h - l).replace(0, np.nan), (c - o).abs(), np.sign(c - o)
    big = body > body.rolling(20).mean().shift(1)
    up_w, dn_w = (h - np.maximum(o, c)) / rng, (np.minimum(o, c) - l) / rng
    open_w = pd.Series(np.where(way > 0, dn_w, up_w), index=df.index)        # the wick on the side the candle opened
    close_w = pd.Series(np.where(way > 0, up_w, dn_w), index=df.index)       # the wick on the side the candle closed
    full = (big & (open_w < 0.05) & (close_w < 0.05)).astype(float) * way
    opening = (big & (open_w < 0.03) & (close_w >= 0.05)).astype(float) * way
    closing = (big & (close_w < 0.03) & (open_w >= 0.05)).astype(float) * way
    hi20, lo20 = h.rolling(20).max().shift(1), l.rolling(20).min().shift(1)
    brk = ((full + closing).clip(-1, 1) * (((way > 0) & (c > hi20)) | ((way < 0) & (c < lo20)))).astype(float)
    D = pd.DataFrame({"full": full, "opening": opening, "closing": closing, "breaks": brk}, index=df.index).fillna(0.0)
    D = D.rolling(3, min_periods=1).apply(lambda x: x[np.abs(x).argmax()], raw=True)
    D["count10"] = (full.abs() + closing.abs()).clip(0, 1).rolling(10, min_periods=1).sum() * 1.0
    return D.add_prefix("cdl11_")


@idea("us_holidays", "scheduled: US public holidays (known years ahead): the day before a holiday, the holiday itself, the day after, days until the next one, and the quiet weeks around Christmas and New Year")
def _us_holidays(df, V):
    from pandas.tseries.holiday import USFederalHolidayCalendar
    t = df.index
    utc = t.tz_convert("UTC") if t.tz is not None else t.tz_localize("UTC")
    dur = (t[1] - t[0]) if len(t) > 1 else pd.Timedelta(hours=1)
    day = pd.DatetimeIndex((utc + dur).tz_convert("America/New_York").tz_localize(None).normalize())   # the New York day the NEXT candle belongs to
    hol = USFederalHolidayCalendar().holidays(start="2009-01-01", end="2040-12-31")      # a fixed list: the same whatever data is loaded
    hv = hol.values.astype("datetime64[D]")
    d = day.values.astype("datetime64[D]")
    nxt = np.clip(np.searchsorted(hv, d, side="left"), 0, len(hv) - 1)
    prv = np.clip(np.searchsorted(hv, d, side="right") - 1, 0, len(hv) - 1)
    to = (hv[nxt] - d).astype(int)
    since = (d - hv[prv]).astype(int)
    b_to = np.busday_count(d, hv[nxt], holidays=hv)          # trading days until the next holiday
    doy_m, doy_d = np.asarray(day.month), np.asarray(day.day)
    return pd.DataFrame({"hol_today": (to == 0).astype(float), "hol_tomorrow": ((b_to <= 1) & (to > 0)).astype(float), "hol_yesterday": ((since >= 1) & (since <= 3) & (np.busday_count(hv[prv], d, holidays=hv) <= 1)).astype(float),
                         "hol_days_to": np.clip(to, 0, 30), "hol_days_since": np.clip(since, 0, 30),
                         "hol_year_end": (((doy_m == 12) & (doy_d >= 22)) | ((doy_m == 1) & (doy_d <= 3))).astype(float)}, index=t)


@idea("trailing_stops", "trailing stop lines: Supertrend and Parabolic SAR: which side of the line price is on, for how many candles, how far away the line is, and the candle where price crosses it")
def _trailing(df, V):
    h, l, c = (df[x].to_numpy(float) for x in ("high", "low", "close"))
    a = _atr(df, 10).bfill().to_numpy(float)
    n = len(c)
    mid = (h + l) / 2
    up, dn = mid + 3 * a, mid - 3 * a
    st, sway = np.zeros(n), np.ones(n)
    fu, fd = up.copy(), dn.copy()
    for i in range(1, n):                                    # Supertrend (ATR 10, 3 times)
        fu[i] = up[i] if (up[i] < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
        fd[i] = dn[i] if (dn[i] > fd[i - 1] or c[i - 1] < fd[i - 1]) else fd[i - 1]
        sway[i] = 1 if c[i] > fu[i - 1] else (-1 if c[i] < fd[i - 1] else sway[i - 1])
        st[i] = fd[i] if sway[i] > 0 else fu[i]
    sar, pway = np.zeros(n), np.ones(n)
    sar[0], ep, af = l[0], h[0], 0.02
    for i in range(1, n):                                    # Wilder's Parabolic SAR (0.02 step, 0.2 max)
        s_ = sar[i - 1] + af * (ep - sar[i - 1])
        if pway[i - 1] > 0:
            s_ = min(s_, l[i - 1], l[i - 2] if i > 1 else l[i - 1])
            if l[i] < s_:
                pway[i], s_, ep, af = -1, ep, l[i], 0.02
            else:
                pway[i] = 1
                if h[i] > ep:
                    ep, af = h[i], min(af + 0.02, 0.2)
        else:
            s_ = max(s_, h[i - 1], h[i - 2] if i > 1 else h[i - 1])
            if h[i] > s_:
                pway[i], s_, ep, af = 1, ep, h[i], 0.02
            else:
                pway[i] = -1
                if l[i] < ep:
                    ep, af = l[i], min(af + 0.02, 0.2)
        sar[i] = s_

    def run(w):
        r = np.zeros(n)
        for i in range(n):
            r[i] = w[i] if (i == 0 or w[i] != w[i - 1]) else r[i - 1] + w[i]
        return np.clip(r, -100, 100)
    an = np.where(a > 0, a, np.nan)
    D = pd.DataFrame({"st_way": sway, "st_run": run(sway), "st_far": np.clip((c - st) / an, -15, 15), "st_flip": np.r_[0.0, (sway[1:] != sway[:-1]) * sway[1:]],
                      "sar_way": pway, "sar_run": run(pway), "sar_far": np.clip((c - sar) / an, -15, 15), "sar_flip": np.r_[0.0, (pway[1:] != pway[:-1]) * pway[1:]],
                      "stops_agree": (sway == pway) * sway}, index=df.index)
    return D.iloc[:, :].fillna(0.0)


@idea("candles_neck_lines", "four continuation candle pairs: on-neck, in-neck and thrusting (after a big candle, a small candle the other way that fails to get back into its body: the move goes on) and separating lines (an opposite candle that opens where the last one opened)")
def _neck(df, V):
    o, h, l, c = (df[x] for x in ("open", "high", "low", "close"))
    a = _atr(df).replace(0, np.nan)
    body, way = (c - o).abs(), np.sign(c - o)
    big1 = body.shift(1) > body.rolling(20).mean().shift(2)
    w1, o1, c1, b1 = way.shift(1), o.shift(1), c.shift(1), body.shift(1)
    opp = (way == -w1) & (w1 != 0) & big1
    back = ((c - c1) * -w1) / b1.replace(0, np.nan)          # how far the second candle climbed back into the first one's body (0 = none, 1 = all)
    small = body < 0.6 * b1
    on_neck = (opp & small & (back.abs() <= 0.05)).astype(float) * w1
    in_neck = (opp & small & (back > 0.05) & (back <= 0.2)).astype(float) * w1
    thrust = (opp & (back > 0.2) & (back < 0.5)).astype(float) * w1
    separating = ((way == -w1) & (way != 0) & ((o - o1).abs() < 0.1 * a) & (body > 0.5 * a) & (body.shift(1) > 0.5 * a)).astype(float) * way
    D = pd.DataFrame({"on_neck": on_neck, "in_neck": in_neck, "thrusting": thrust, "separating": separating}, index=df.index).fillna(0.0)
    D = D.rolling(3, min_periods=1).apply(lambda x: x[np.abs(x).argmax()], raw=True)
    return D.add_prefix("cdl12_")


@idea("fed_speakers", "Fed speeches: how many Fed governors spoke in the last day and the last 5 days, hours since the Fed chair last spoke, and the scheduled quiet period before each rate meeting when they are not allowed to speak")
def _fed_speakers(df, V):
    from . import macro
    if not macro.SPEECH_PATH.exists():
        return pd.DataFrame(index=df.index)
    P = pd.read_parquet(macro.SPEECH_PATH)
    t = df.index
    dur = (t[1] - t[0]) if len(t) > 1 else pd.Timedelta(hours=1)
    end = (t + dur).tz_convert("UTC") if t.tz is not None else (t + dur).tz_localize("UTC")
    when = pd.DatetimeIndex(P["when"]).tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT").tz_convert("UTC") + pd.Timedelta(hours=2)   # counted 2 hours after its start: by then it has been given
    ok = ~when.isna()
    when, chair = when[ok], P["chair"].to_numpy(float)[ok]
    hours = lambda x: np.asarray((x - pd.Timestamp("2000-01-01", tz="UTC")).total_seconds() / 3600.0)
    w = hours(when)
    order = np.argsort(w)
    w, ch = w[order], chair[order]
    e, unit = hours(end), 1.0
    upto = np.searchsorted(w, e, side="right")               # speeches given before this candle closed
    day1 = upto - np.searchsorted(w, e - 24 * unit, side="right")
    day5 = upto - np.searchsorted(w, e - 120 * unit, side="right")
    cw = w[ch > 0]
    ci = np.searchsorted(cw, e, side="right")
    since_chair = np.where(ci > 0, (e - cw[np.clip(ci - 1, 0, max(len(cw) - 1, 0))]) / unit, 999) if len(cw) else np.full(len(e), 999.0)
    meet = pd.DatetimeIndex([pd.Timestamp(f"{d} 14:00", tz="America/New_York") for d in FOMC]).tz_convert("UTC")
    start = (meet - pd.Timedelta(days=11)).normalize()       # the quiet period starts the second Saturday before the meeting
    q = np.zeros(len(e))
    endn = end.tz_convert("UTC")
    for s0, m in zip(start, meet):
        q[(endn >= s0) & (endn <= m)] = 1.0
    return pd.DataFrame({"spk_day": np.clip(day1, 0, 10), "spk_5days": np.clip(day5, 0, 30), "spk_chair_ago": np.clip(since_chair, 0, 240), "spk_quiet": q}, index=t)


@idea("pitchfork", "Andrews pitchfork: a middle line drawn from the third-last swing through the middle of the last two swings, with a parallel line through each of them: where price sits between the lines, how steep the fork is, and whether price has left it")
def _pitchfork(df, V):
    h, l, c = (df[x].to_numpy(float) for x in ("high", "low", "close"))
    a = _atr(df).replace(0, np.nan).to_numpy(float)
    k, n = 3, len(c)
    hi = (df["high"] == df["high"].rolling(2 * k + 1, center=True).max()).to_numpy()
    lo = (df["low"] == df["low"].rolling(2 * k + 1, center=True).min()).to_numpy()
    sw: list[list] = []                                      # the swings as they are KNOWN at each candle: [where, kind, price]
    pos, slope, out, mid, age = (np.zeros(n) for _ in range(5))
    for t in range(n):
        j = t - k                                            # a swing at candle j is only known k candles later
        if j >= k:
            for kind, flag, px in ((1, hi[j], h[j]), (-1, lo[j], l[j])):
                if flag:
                    if sw and sw[-1][1] == kind:
                        if (px - sw[-1][2]) * kind > 0:
                            sw[-1] = [j, kind, px]
                    else:
                        sw.append([j, kind, px])
            if len(sw) > 4:
                del sw[0]
        if len(sw) >= 3 and a[t] == a[t]:
            (ja, _, pa), (jb, _, pb), (jc, _, pc) = sw[-3:]
            jm, pm = (jb + jc) / 2, (pb + pc) / 2
            half = abs(pc - pb) / 2
            if jm > ja and half > 0:
                sl = (pm - pa) / (jm - ja)
                line = pa + sl * (t - ja)
                pos[t] = np.clip((c[t] - line) / half, -4, 4)
                slope[t] = np.clip(sl / a[t], -2, 2)
                out[t] = 1.0 if pos[t] > 1 else (-1.0 if pos[t] < -1 else 0.0)
                mid[t] = 1.0 if abs(pos[t]) < 0.15 else 0.0
                age[t] = min(t - jc, 60)
    return pd.DataFrame({"pf_pos": pos, "pf_slope": slope, "pf_outside": out, "pf_at_middle": mid, "pf_age": age}, index=df.index)


@idea("candles_matching", "three rarer candle pairs: matching low / matching high (two candles in a row close at the same price after a run: a floor or a ceiling), homing pigeon (a small candle of the SAME colour inside the last one) and stick sandwich (two same-colour candles with the same close around an opposite one)")
def _matching(df, V):
    o, h, l, c = (df[x] for x in ("open", "high", "low", "close"))
    a = _atr(df).replace(0, np.nan)
    body, way = (c - o).abs(), np.sign(c - o)
    run = (c.shift(1) - c.shift(6)) / a                      # the move over the 5 candles before the pair
    same_close = (c - c.shift(1)).abs() < 0.05 * a
    big1 = body.shift(1) > body.rolling(20).mean().shift(2)
    match = (same_close & (way == way.shift(1)) & (way != 0) & big1 & (run * way > 1)).astype(float) * -way      # two down closes at one price after a fall: a floor (+1)
    top, bot = np.maximum(o, c), np.minimum(o, c)
    pigeon = ((way == way.shift(1)) & (way != 0) & big1 & (top <= top.shift(1) + 0.15 * a) & (bot >= bot.shift(1) - 0.15 * a) & (body < 0.6 * body.shift(1)) & (run * way > 1)).astype(float) * -way
    sandwich = ((way == way.shift(2)) & (way.shift(1) == -way) & (way != 0) & ((c - c.shift(2)).abs() < 0.05 * a) & (body > 0.5 * a)).astype(float) * -way
    D = pd.DataFrame({"matching": match, "homing_pigeon": pigeon, "stick_sandwich": sandwich}, index=df.index).fillna(0.0)
    D = D.rolling(3, min_periods=1).apply(lambda x: x[np.abs(x).argmax()], raw=True)
    return D.add_prefix("cdl13_")


@idea("fed_testimony", "scheduled news: the Fed chair answering questions in Congress (the twice-a-year Monetary Policy Report and other hearings): hours until the next hearing (announced ahead), hours since the last, and the move since it started")
def _fed_testimony(df, V):
    from . import macro
    if not macro.TESTIMONY_PATH.exists():
        return pd.DataFrame(index=df.index)
    P = pd.read_parquet(macro.TESTIMONY_PATH)
    P = P[P["chair"] > 0]
    t, c, a = df.index, df["close"], _atr(df).replace(0, np.nan)
    dur = (t[1] - t[0]) if len(t) > 1 else pd.Timedelta(hours=1)
    end = (t + dur).tz_convert("UTC") if t.tz is not None else (t + dur).tz_localize("UTC")
    when = pd.DatetimeIndex(P["when"]).tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT").tz_convert("UTC")
    ok = ~when.isna()
    hours = lambda x: np.asarray((x - pd.Timestamp("2000-01-01", tz="UTC")).total_seconds() / 3600.0)
    w, rep = hours(when[ok]), P["report"].to_numpy(float)[ok]
    order = np.argsort(w)
    w, rep = w[order], rep[order]
    e = hours(end)
    nxt = np.searchsorted(w, e, side="left")                 # the first hearing that starts at or after this candle's close
    to = np.where(nxt < len(w), w[np.clip(nxt, 0, len(w) - 1)] - e, 999.0)
    since = np.where(nxt > 0, e - w[np.clip(nxt - 1, 0, len(w) - 1)], 999.0)
    big = np.where((nxt < len(w)) & (to <= 48), rep[np.clip(nxt, 0, len(w) - 1)], 0.0) + np.where((nxt > 0) & (since <= 24), rep[np.clip(nxt - 1, 0, len(w) - 1)], 0.0)
    last = pd.Series(nxt, index=t)
    ref = c.shift(1).where(last != last.shift(1)).groupby(last).transform("first")
    return pd.DataFrame({"tst_in": np.clip(to, 0, 48), "tst_ago": np.clip(since, 0, 96), "tst_report": np.clip(big, 0, 1),
                         "tst_move": ((c - ref) / a).where(since <= 24, 0.0).fillna(0.0).clip(-15, 15)}, index=t)


@idea("harmonic_xabcd", "five-point harmonic patterns (Gartley, bat, butterfly, crab): four swings whose sizes follow set ratios, ending at a point where price is expected to turn: which pattern, which way, how well the ratios fit, how far price is from the turning point")
def _xabcd(df, V):
    h, l, c = (df[x].to_numpy(float) for x in ("high", "low", "close"))
    a = _atr(df).replace(0, np.nan).to_numpy(float)
    k, n = 3, len(c)
    hi = (df["high"] == df["high"].rolling(2 * k + 1, center=True).max()).to_numpy()
    lo = (df["low"] == df["low"].rolling(2 * k + 1, center=True).min()).to_numpy()
    RULES = {1: ((0.55, 0.68), (1.13, 1.75), (0.70, 0.86)),      # Gartley: B retraces ~0.618 of XA, CD ~1.27-1.62 of BC, D at ~0.786 of XA
             2: ((0.35, 0.52), (1.50, 2.80), (0.82, 0.94)),      # bat:       B ~0.382-0.5,  D at ~0.886
             3: ((0.72, 0.84), (1.50, 2.80), (1.20, 1.70)),      # butterfly: B ~0.786,      D beyond X at ~1.27-1.62
             4: ((0.35, 0.65), (2.20, 3.80), (1.50, 1.75))}      # crab:      B ~0.382-0.618, D beyond X at ~1.618
    sw: list[list] = []                                      # swings as they are KNOWN at each candle
    side, kind, fit, dist, age = (np.zeros(n) for _ in range(5))
    live = None                                              # (side, kind, fit, price of D, candle where it became known)
    for t in range(n):
        j = t - k
        changed = False
        if j >= k:
            for kd, flag, px in ((1, hi[j], h[j]), (-1, lo[j], l[j])):
                if flag:
                    if sw and sw[-1][1] == kd:
                        if (px - sw[-1][2]) * kd > 0:
                            sw[-1] = [j, kd, px]
                            changed = True
                    else:
                        sw.append([j, kd, px])
                        changed = True
            if len(sw) > 6:
                del sw[0]
        if changed and len(sw) >= 5:
            (_, _, X), (_, _, A), (_, _, B), (_, _, C), (_, kD, D) = sw[-5:]
            xa, ab, bc, cd = A - X, B - A, C - B, D - C
            live = None
            if xa != 0 and bc != 0 and ab != 0:
                rb, rc, rd, rbc = abs(ab / xa), abs(cd / bc), abs((D - A) / xa), abs(bc / ab)
                if 0.35 <= rbc <= 0.92:
                    for name, ((b0, b1), (c0, c1), (d0, d1)) in RULES.items():
                        if b0 <= rb <= b1 and c0 <= rc <= c1 and d0 <= rd <= d1:
                            mid = lambda v, lo_, hi_: 1 - abs(v - (lo_ + hi_) / 2) / ((hi_ - lo_) / 2)
                            live = (-kD, name, (mid(rb, b0, b1) + mid(rd, d0, d1)) / 2, D, t)     # D is a low → buy (+1)
                            break
        if live is not None and a[t] == a[t]:
            if t - live[4] > 20:
                live = None
            else:
                side[t], kind[t], fit[t] = live[0], live[1] * live[0], live[2]
                dist[t] = np.clip((c[t] - live[3]) / a[t], -10, 10)
                age[t] = t - live[4] + 1
    return pd.DataFrame({"xabcd_side": side, "xabcd_kind": kind, "xabcd_fit": fit, "xabcd_dist": dist, "xabcd_age": age}, index=df.index)


@idea("candles_five_bar", "two five-candle patterns: ladder bottom / top (three or four candles one way, the last with a long wick against the move, then a strong candle the other way) and breakaway (a big candle, three small ones that keep drifting the same way, then a big candle back through them)")
def _five_bar(df, V):
    o, h, l, c = (df[x] for x in ("open", "high", "low", "close"))
    a = _atr(df).replace(0, np.nan)
    body, way = (c - o).abs(), np.sign(c - o)
    avg = body.rolling(20).mean().shift(5)
    w = lambda i: way.shift(i)
    # ladder: candles −4, −3, −2 the same way, candle −1 the same way with a long wick against it, candle 0 strong the other way closing past candle −1's open
    wick_against = pd.Series(np.where(w(1) < 0, h.shift(1) - o.shift(1), o.shift(1) - l.shift(1)), index=df.index)
    ladder = ((w(4) == w(3)) & (w(3) == w(2)) & (w(2) == w(1)) & (w(1) != 0) & (way == -w(1)) & (wick_against > body.shift(1)) & (body > avg)
              & (((way > 0) & (c > o.shift(1))) | ((way < 0) & (c < o.shift(1))))).astype(float) * way
    # breakaway: candle −4 big, candles −3 … −1 small and drifting the same way, candle 0 big the other way, closing back inside candle −4's body
    small = (body.shift(1) < 0.7 * avg) & (body.shift(2) < 0.7 * avg) & (body.shift(3) < 0.7 * avg)
    drift = ((c.shift(1) - c.shift(4)) * w(4)) > 0
    back = ((way > 0) & (c > c.shift(4)) & (c < o.shift(4))) | ((way < 0) & (c < c.shift(4)) & (c > o.shift(4)))
    breakaway = ((body.shift(4) > 1.3 * avg) & (w(4) != 0) & small & drift & (way == -w(4)) & (body > avg) & back).astype(float) * way
    D = pd.DataFrame({"ladder": ladder, "breakaway": breakaway}, index=df.index).fillna(0.0)
    D = D.rolling(3, min_periods=1).apply(lambda x: x[np.abs(x).argmax()], raw=True)
    return D.add_prefix("cdl14_")


@idea("fed_press", "UNSCHEDULED Fed news: announcements about money and rates that are NOT the routine statement, minutes or forecasts (emergency moves, new programmes): hours since the last one, how many in the last 5 and 30 days")
def _fed_press(df, V):
    from . import macro
    if not macro.PRESS_PATH.exists():
        return pd.DataFrame(index=df.index)
    P = pd.read_parquet(macro.PRESS_PATH)
    P = P[P["money"] > 0]
    t = df.index
    dur = (t[1] - t[0]) if len(t) > 1 else pd.Timedelta(hours=1)
    end = (t + dur).tz_convert("UTC") if t.tz is not None else (t + dur).tz_localize("UTC")
    when = pd.DatetimeIndex(P["when"]).tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT").tz_convert("UTC")
    ok = ~when.isna()
    hours = lambda x: np.asarray((x - pd.Timestamp("2000-01-01", tz="UTC")).total_seconds() / 3600.0)
    w, routine = hours(when[ok]), P["routine"].to_numpy(float)[ok]
    order = np.argsort(w)
    w, routine = w[order], routine[order]
    news = w[routine == 0]                                   # only what was not on the calendar
    e = hours(end)
    upto = np.searchsorted(news, e, side="right")            # published before this candle closed
    since = np.where(upto > 0, e - news[np.clip(upto - 1, 0, max(len(news) - 1, 0))], 999.0) if len(news) else np.full(len(e), 999.0)
    return pd.DataFrame({"fp_ago": np.clip(since, 0, 240), "fp_fresh": (since <= 6).astype(float),
                         "fp_5days": np.clip(upto - np.searchsorted(news, e - 120, side="right"), 0, 10),
                         "fp_30days": np.clip(upto - np.searchsorted(news, e - 720, side="right"), 0, 30)}, index=t)


@idea("fair_value_gap", "fair value gap (imbalance): three candles where the first and the third do not overlap, so price ran through a zone without trading back: the nearest unfilled gap above and below, how far away, how many are open, and price coming back into one")
def _fvg(df, V):
    h, l, c = (df[x].to_numpy(float) for x in ("high", "low", "close"))
    a = _atr(df).replace(0, np.nan).to_numpy(float)
    n = len(c)
    ups: list[list] = []                                     # open gaps left by a rise: [bottom, top, candle]; price falling back fills them
    dns: list[list] = []
    up_d, dn_d, n_up, n_dn, inside, fresh = (np.zeros(n) for _ in range(6))
    for t in range(n):
        if t >= 2 and a[t] == a[t]:
            if l[t] > h[t - 2] and (l[t] - h[t - 2]) > 0.2 * a[t]:
                ups.append([h[t - 2], l[t], t]); fresh[t] = 1.0
            elif h[t] < l[t - 2] and (l[t - 2] - h[t]) > 0.2 * a[t]:
                dns.append([h[t], l[t - 2], t]); fresh[t] = -1.0
        ups = [g for g in ups if not (g[2] < t and l[t] <= g[0]) and t - g[2] <= 300][-20:]      # filled once price trades through the whole zone
        dns = [g for g in dns if not (g[2] < t and h[t] >= g[1]) and t - g[2] <= 300][-20:]
        n_up[t], n_dn[t] = len(ups), len(dns)
        if a[t] == a[t]:
            below = [g for g in ups if g[2] < t]
            above = [g for g in dns if g[2] < t]
            if below:
                g = max(below, key=lambda g: g[1])           # the nearest rise-gap under price
                up_d[t] = np.clip((c[t] - g[1]) / a[t], -5, 20)
                if l[t] <= g[1]:
                    inside[t] = 1.0                          # price dipped back into it: a buy zone
            if above:
                g = min(above, key=lambda g: g[0])
                dn_d[t] = np.clip((g[0] - c[t]) / a[t], -5, 20)
                if h[t] >= g[0]:
                    inside[t] = -1.0 if inside[t] == 0 else 0.0
    return pd.DataFrame({"fvg_below": up_d, "fvg_above": dn_d, "fvg_n_below": n_up, "fvg_n_above": n_dn, "fvg_inside": inside, "fvg_new": fresh,
                         "fvg_balance": n_up - n_dn}, index=df.index)


@idea("candles_three_rare", "three rarer three-candle patterns: deliberation (two long candles, then a small one: the run is hesitating), two crows (a long up candle, a down candle above it, then a bigger down candle falling back into the first) and unique three river bottom (a long down candle, a hammer making a new low inside it, then a small up candle)")
def _three_rare(df, V):
    o, h, l, c = (df[x] for x in ("open", "high", "low", "close"))
    a = _atr(df).replace(0, np.nan)
    body, way = (c - o).abs(), np.sign(c - o)
    avg = body.rolling(20).mean().shift(3)
    w1, w2, b1, b2 = way.shift(1), way.shift(2), body.shift(1), body.shift(2)
    long2 = (b2 > 1.2 * avg) & (b1 > 1.2 * avg) & (w1 == w2) & (w1 != 0)
    delib = (long2 & (body < 0.4 * avg) & (((w1 > 0) & (c >= c.shift(1) - 0.1 * a)) | ((w1 < 0) & (c <= c.shift(1) + 0.1 * a)))).astype(float) * -w1     # after two long up candles: bearish (−1)
    crows = ((w2 > 0) & (b2 > 1.2 * avg) & (w1 < 0) & (c.shift(1) >= c.shift(2) - 0.15 * a) & (way < 0) & (body > b1) & (c < c.shift(2)) & (c > o.shift(2))).astype(float) * -1.0
    mirror = ((w2 < 0) & (b2 > 1.2 * avg) & (w1 > 0) & (c.shift(1) <= c.shift(2) + 0.15 * a) & (way > 0) & (body > b1) & (c > c.shift(2)) & (c < o.shift(2))).astype(float)
    low_wick1 = np.minimum(o.shift(1), c.shift(1)) - l.shift(1)
    river = ((w2 < 0) & (b2 > 1.2 * avg) & (l.shift(1) < l.shift(2)) & (low_wick1 > 2 * b1) & (np.minimum(o.shift(1), c.shift(1)) >= c.shift(2) - 0.1 * a)
             & (way > 0) & (body < 0.6 * avg) & (c < c.shift(1) + 0.3 * a)).astype(float)
    D = pd.DataFrame({"deliberation": delib, "two_crows": crows + mirror, "three_river": river}, index=df.index).fillna(0.0)
    D = D.rolling(3, min_periods=1).apply(lambda x: x[np.abs(x).argmax()], raw=True)
    return D.add_prefix("cdl15_")


@idea("wiki_world", "world trouble: how many people read the Wikipedia pages on war, sanctions, tariffs, bank runs, financial crisis, US debt, nuclear war and safe havens (two days ago against the usual level): gold is bought in a crisis")
def _wiki_world(df, V):
    from . import macro
    return macro.wiki_inputs(df.index, macro.WIKI_WORLD_PATH)


@idea("crypto_winners_5", "the five that helped on crypto, all together: bollinger, yesterday levels, breakout, candle streak, candle shape")
def _winners5(df, V):
    return pd.concat([f(df, V) for f in (_boll, _yesterday, _breakout, _streak, _shape)], axis=1)


# ───────────── the OLD model's inputs, one by one (python -m research.idea_lab --old) ─────────────

CUR: dict = {}                                             # the full input table of the market being prepared


def register_old(code: str) -> list[str]:
    """Every input the OLD 123-input model had that the simple model does not use becomes its own idea: old_<name>."""
    df, X, V, _ = prepare(code, "3h", *MAIN["3h"][:2], mtf=True)
    have = set(simple_inputs(df, V).columns)
    names = []
    for c in [c for c in list(X.columns) + list(V.columns) if c not in have]:
        if f"old_{c}" in IDEAS:
            continue

        def one(df, V, c=c):
            X = CUR.get("X")
            return X[[c]] if X is not None and c in X else V[[c]] if c in V else pd.DataFrame(index=df.index)
        IDEAS[f"old_{c}"] = (f"old model input: {c}", one)
        names.append(f"old_{c}")
    return names


def winners(kind: str, group: str, rows: int) -> list[str]:
    """The old inputs that passed (better in most runs on both years) for this kind of market."""
    p = _file(kind, group, rows)
    done = json.loads(p.read_text()) if p.exists() else {}
    out = []
    for n in IDEAS:
        d = _diffs(done, n) if n.startswith("old_") and not n.startswith("old_winners") else None
        if d and _verdict(d["2025"], d["2026"]).startswith("✅"):
            out.append(n)
    return out


def _diffs(done: dict, name: str):
    r = done.get("ideas", {}).get(name, {})
    runs = [k for k in sorted((k for k in r if k.isdigit()), key=int) if all(e in r[k] and f"{k}|{e}" in done.get("base", {}) for e in EXAMS)]
    return {e: np.array([r[k][e][0] - done["base"][f"{k}|{e}"][0] for k in runs]) for e in EXAMS} if runs else None


# ───────────────────────────── the tester ─────────────────────────────

def _file(kind: str, group: str, rows: int = 60000):
    p = RESULTS / "progress" / f"ideas_{kind}_{group}_{rows}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _verdict(d25: np.ndarray, d26: np.ndarray) -> str:
    n, need = len(d25), math.ceil(0.75 * len(d25))
    w25, w26 = int((d25 > 0).sum()), int((d26 > 0).sum())
    if n >= 4 and w25 >= need and w26 >= need and d25.mean() > 0 and d26.mean() > 0:
        return "✅ HELPS"
    if w25 <= n - need and w26 <= n - need and d25.mean() < 0 and d26.mean() < 0:
        return "❌ worse"
    return "➖ no real difference"


def board(group: str = "long", rows: int = 60000, prefix: str = "") -> None:
    found = False
    for kind in ("crypto", "gold", "forex"):
        p = _file(kind, group, rows)
        if not p.exists():
            continue
        done = json.loads(p.read_text())
        table = []
        for name in IDEAS:
            if name.startswith("old_") != bool(prefix):          # the old inputs have their own scoreboard (--old)
                continue
            d = _diffs(done, name)
            if d is None:
                continue
            table.append((d["2025"].mean() + d["2026"].mean(), name, d, len(d["2025"])))
        if not table:
            continue
        found = True
        b = {e: np.mean([v[0] for k, v in done["base"].items() if k.endswith("|" + e)]) for e in EXAMS}
        print(f"\n🏆 SCOREBOARD · {kind.upper()} · {', '.join(GROUPS[group][0])} · the model now: {b['2025']:.1f}% on 2025, {b['2026']:.1f}% on 2026")
        print(f"   {'idea':<28}{'result':<24}{'2025 (points, runs better)':<30}{'2026 (points, runs better)':<30}")
        for _, name, d, n in sorted(table, key=lambda x: -x[0]):
            cell = lambda e: f"{d[e].mean():+.2f}   {int((d[e] > 0).sum())} of {n}".ljust(30)
            print(f"   {name:<28}{_verdict(d['2025'], d['2026']):<24}{cell('2025')}{cell('2026')}")
    if not found:
        print("Nothing tested yet. Start with:  python -m research.idea_lab")
    else:
        print("\n   points = how much better (+) or worse (−) than the model now, when ≥ 55% sure. ✅ needs both years.")


def lab(codes: list[str], kind: str, group: str, names: list[str], runs: int, rows: int) -> None:
    p = _file(kind, group, rows)
    done = json.loads(p.read_text()) if p.exists() else {}
    done.setdefault("base", {}); done.setdefault("ideas", {})
    done["ideas"] = {k: v for k, v in done["ideas"].items() if v.get("stopped") != "no data"}
    todo = [n for n in names if len(done["ideas"].get(n, {})) < runs and not done["ideas"].get(n, {}).get("stopped")]
    todo = [n for n in todo if not _stopped(done, n)]
    if not todo:
        print(f"   {kind}: every idea is already tested", flush=True)
        return
    tfs = GROUPS[group][0]
    data, cols_of = [], {}
    for tf in tfs:
        for code in codes:
            df, X, V, _ = prepare(code, tf, *MAIN[tf][:2], mtf=True)
            CUR["X"], CUR["code"], CUR["tf"] = X, code, tf
            parts = [simple_inputs(df, V)]
            for n in todo:
                F = IDEAS[n][1](df, V).reindex(V.index).astype("float32").add_prefix(f"idea_{n}__")
                cols_of[n] = list(F.columns)
                parts.append(F)
            M = pd.concat(parts, axis=1)
            for tag, (Hn, barrier) in targets(tf).items():
                y = labels.triple_barrier(df, Hn, barrier)["label"].reindex(M.index)
                data.append((tf, MARKETS[code].kind, Hn, barrier, M, y))
        print(f"   {tf}: inputs ready", flush=True)

    def sample(run_: int, exam: str):
        a, b = EXAMS[exam]
        rng = np.random.default_rng(900 + 10 * run_ + (exam == "2026"))
        trX, trY, te = [], [], []
        for tf, k, Hn, barrier, M, y in data:
            known = y.notna().to_numpy()
            ok = np.flatnonzero(known & (M.index < a - GAP))
            pick = np.sort(rng.choice(ok, min(rows, int(0.7 * len(ok))), replace=False))
            trX.append(with_extra(M.iloc[pick], tf, k, Hn, barrier)); trY.append(y.iloc[pick].astype(int).to_numpy())
            m = known & (M.index >= a) & ((M.index < b - GAP) if b is not None else True)
            te.append((with_extra(M[m], tf, k, Hn, barrier), y[m].astype(int).to_numpy()))
        return pd.concat(trX, ignore_index=True), np.concatenate(trY), te

    def score(Xtr, ytr, te, cols):
        model = new_model().fit(Xtr[cols], ytr)
        w = n_ = 0
        for Xte, yte in te:
            pr = model.predict_proba(Xte[cols])[:, 1]
            sure = np.abs(pr - 0.5) >= 0.05
            w += int((((pr >= 0.5) == (yte == 1)) & sure).sum()); n_ += int(sure.sum())
        return [w / n_ * 100 if n_ else 50.0, n_]

    for n in todo:
        if not cols_of[n]:
            print(f"   {n}: not possible on {kind} (no data for it)", flush=True)
            continue                                         # not saved: it is tried again once the data is there
        print(f"\n🔬 {kind.upper()} · testing: {n} — {IDEAS[n][0]}  ({len(cols_of[n])} new inputs)", flush=True)
        got = done["ideas"].setdefault(n, {})
        for run_ in range(runs):
            if str(run_) in got and len(got[str(run_)]) == len(EXAMS):
                continue
            t0, got_run = time.time(), got.setdefault(str(run_), {})
            for exam in EXAMS:
                if exam in got_run and f"{run_}|{exam}" in done["base"]:
                    continue
                Xtr, ytr, te = sample(run_, exam)
                plain = [c for c in Xtr.columns if not c.startswith("idea_")]
                if f"{run_}|{exam}" not in done["base"]:          # the model now: trained once per sample, reused for every idea
                    done["base"][f"{run_}|{exam}"] = score(Xtr, ytr, te, plain)
                got_run[exam] = score(Xtr, ytr, te, plain + cols_of[n])
                p.write_text(json.dumps(done))
            d = {e: got_run[e][0] - done["base"][f"{run_}|{e}"][0] for e in EXAMS}
            print(f"   run {run_ + 1} of {runs}: 2025 {d['2025']:+.2f} points · 2026 {d['2026']:+.2f} points   ({(time.time() - t0) / 60:.0f} min)", flush=True)
            ks = [k for k in got if k.isdigit()]
            if len(ks) >= 3 and len(ks) < runs and all(got[k][e][0] <= done["base"][f"{k}|{e}"][0] for k in ks for e in EXAMS):
                got["stopped"] = "worse in every run so far"       # no point spending hours on it
                p.write_text(json.dumps(done))
                print("   stopped early: worse than the model now in every run on both years", flush=True)
                break
        ks = [k for k in got if k.isdigit()]
        d25 = np.array([got[k]["2025"][0] - done["base"][f"{k}|2025"][0] for k in ks])
        d26 = np.array([got[k]["2026"][0] - done["base"][f"{k}|2026"][0] for k in ks])
        print(f"   → {n}: {_verdict(d25, d26)} · 2025 {d25.mean():+.2f} points · 2026 {d26.mean():+.2f} points", flush=True)


def _stopped(done: dict, n: str) -> bool:
    return bool(done.get("ideas", {}).get(n, {}).get("stopped"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--board", action="store_true", help="only show the scoreboard")
    ap.add_argument("--only", choices=["crypto", "gold", "forex"], help="one kind of market")
    ap.add_argument("--ideas", nargs="*", help="only these ideas (default: all)")
    ap.add_argument("--group", choices=list(GROUPS), default="long", help="long = 1h and 3h (default), short = 5m to 30m")
    ap.add_argument("--runs", type=int, default=6, help="training runs per idea (default 6)")
    ap.add_argument("--rows", type=int, default=60000, help="learning examples per market × look-ahead")
    ap.add_argument("--list", action="store_true", help="show the ideas on the list")
    ap.add_argument("--old", action="store_true", help="ROUND 1: every input of the old model, one by one, on top of the two inputs")
    ap.add_argument("--combo", nargs="+", help="test these ideas TOGETHER as one (old inputs without the old_ prefix are fine)")
    ap.add_argument("--combo-name", default="combo", help="name for the --combo on the scoreboard")
    ap.add_argument("--old-winners", action="store_true", help="ROUND 2: only the old inputs that passed round 1, all together")
    a = ap.parse_args()
    mk = [m for m in MARKETS if (store.PRICES / f"{m}_5m.parquet").exists()]
    old = register_old(mk[0]) if (a.old or a.old_winners) and mk else []
    if a.list:
        for n, (what, _) in IDEAS.items():
            print(f"   {n:<28}{what}")
        raise SystemExit(0)
    if a.board:
        board(a.group, a.rows, "old_" if old else "")
        raise SystemExit(0)
    bad = [n for n in (a.ideas or []) if n not in IDEAS]
    if bad:
        raise SystemExit(f"Not on the list: {', '.join(bad)}. See  python -m research.idea_lab --list")
    if not mk:
        raise SystemExit("No price history here. Run  python download_history.py  first.")
    kinds = [k for k in ("gold", "forex", "crypto") if any(MARKETS[c].kind == k for c in mk) and a.only in (None, k)]
    if a.combo:
        old = old or register_old(mk[0])
        parts = [n if n in IDEAS else f"old_{n}" for n in a.combo]
        missing = [n for n in parts if n not in IDEAS]
        if missing:
            print(f"   not available on this computer, left out: {', '.join(missing)}", flush=True)
        parts = [n for n in parts if n in IDEAS]
        name = f"old_combo_{a.combo_name}"
        IDEAS[name] = (f"{len(parts)} inputs together: {', '.join(parts)}", lambda df, V, parts=tuple(parts): pd.concat([IDEAS[w][1](df, V) for w in parts], axis=1))
        for kind in kinds:
            lab([c for c in mk if MARKETS[c].kind == kind], kind, a.group, [name], max(a.runs, 12), a.rows)
        raise SystemExit(0)
    if a.old_winners:                                       # round 2: the winners of round 1 together, per kind of market
        for kind in kinds:
            win = winners(kind, a.group, a.rows)
            print(f"\n🥇 ROUND 2 · {kind.upper()} · {len(win)} old inputs passed round 1: {', '.join(w[4:] for w in win) or 'none'}", flush=True)
            if len(win) < 2:
                print("   fewer than two passed, so there is nothing to combine", flush=True)
                continue
            name = f"old_winners_{kind}"
            IDEAS[name] = (f"the {len(win)} old inputs that passed round 1 on {kind}, together",
                           lambda df, V, win=tuple(win): pd.concat([IDEAS[w][1](df, V) for w in win], axis=1))
            lab([c for c in mk if MARKETS[c].kind == kind], kind, a.group, [name], max(a.runs, 12), a.rows)
        board(a.group, a.rows, "old_")
        raise SystemExit(0)
    names = a.ideas or (old if a.old else [n for n in IDEAS if not n.startswith("old_")])
    print(f"🧪 IDEA LAB · {len(names)} ideas · {', '.join(kinds)} · candles {', '.join(GROUPS[a.group][0])} · {a.runs} runs each", flush=True)
    for kind in kinds:
        lab([c for c in mk if MARKETS[c].kind == kind], kind, a.group, names, a.runs, a.rows)
    board(a.group, a.rows, "old_" if a.old else "")
