"""Eight more chart patterns, found the same way as the twelve in engine/strategies/chart_patterns.py:
turning points with k candles on each side (a turning point at candle i is only known at candle i + k), and each
pattern "fires" on the candle where price does what the pattern is about. +1 = bullish, −1 = bearish.

  triple_top / triple_bottom   three highs (lows) at the same level, then a close through the level between them
  sym_triangle                 falling highs and rising lows squeezing together → follows the side it breaks out of
  rectangle                    flat ceiling and flat floor → follows the side it breaks out of
  cup_handle                   a rounded dip back to the old high, a small dip (the handle), then a close above → +1
  rounding_bottom              a slow U-shaped turn, then a close above where the U started → +1
  channel                      two parallel sloping lines: a bounce off the floor of a rising channel → +1,
                               a rejection at the ceiling of a falling channel → −1
  broadening                   swings getting wider (megaphone): a rejection at its upper line → −1,
                               a bounce off its lower line → +1

Like the other chart patterns, each signal is then held for 6 candles as a model input.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from engine.features import indicators as ta

NAMES = {"triple_top": "Triple top", "triple_bottom": "Triple bottom", "sym_triangle": "Symmetrical triangle",
         "rectangle": "Rectangle", "cup_handle": "Cup and handle", "rounding_bottom": "Rounding bottom",
         "channel": "Channel", "broadening": "Broadening (megaphone)"}
HOLD = 6


def detect(df: pd.DataFrame, k: int = 4, window: int = 160) -> pd.DataFrame:
    o, h, l, c = (df[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    atr = ta.atr(df, 14).to_numpy()
    n = len(df)
    out = {name: np.zeros(n, dtype=np.int8) for name in NAMES}
    highs: list[tuple[int, float]] = []
    lows: list[tuple[int, float]] = []
    fired: dict[str, int] = {}
    last_fire: dict[str, int] = {}

    def emit(name: str, t: int, key: int, direction: int) -> None:
        if fired.get(name) == key or t - last_fire.get(name, -10 ** 9) < 15:
            return
        fired[name], last_fire[name] = key, t
        out[name][t] = direction

    def fit(pts):
        s, b = np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)
        return s, b

    for t in range(2 * k + 1, n):
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        i = t - k
        if h[i] == h[i - k:i + k + 1].max():
            highs.append((i, h[i]))
        if l[i] == l[i - k:i + k + 1].min():
            lows.append((i, l[i]))
        H = [p for p in highs[-12:] if p[0] >= t - window]
        L = [p for p in lows[-12:] if p[0] >= t - window]
        up_cross = lambda lvl, prev: c[t] > lvl and c[t - 1] <= prev
        dn_cross = lambda lvl, prev: c[t] < lvl and c[t - 1] >= prev

        # ── triple top / bottom ──
        if len(H) >= 3:
            (i1, h1), (i2, h2), (i3, h3) = H[-3:]
            top = max(h1, h2, h3)
            if top - min(h1, h2, h3) <= 0.7 * a and i2 - i1 >= 4 and i3 - i2 >= 4 and t - i3 <= 40:
                neck = l[i1:i3 + 1].min()
                if top - neck >= 2 * a and h[i3 + 1:t + 1].max(initial=-np.inf) <= top + 0.3 * a and dn_cross(neck, neck):
                    emit("triple_top", t, i3, -1)
        if len(L) >= 3:
            (i1, l1), (i2, l2), (i3, l3_) = L[-3:]
            bot = min(l1, l2, l3_)
            if max(l1, l2, l3_) - bot <= 0.7 * a and i2 - i1 >= 4 and i3 - i2 >= 4 and t - i3 <= 40:
                neck = h[i1:i3 + 1].max()
                if neck - bot >= 2 * a and l[i3 + 1:t + 1].min(initial=np.inf) >= bot - 0.3 * a and up_cross(neck, neck):
                    emit("triple_bottom", t, i3, 1)

        # ── cup and handle: left rim A, a deep rounded dip, right rim B at the same height, a shallow handle, break-out ──
        if len(H) >= 2:
            ib, hb = H[-1]
            if 3 <= t - ib <= 25:
                for ia, ha in reversed(H[:-1]):
                    span = ib - ia
                    if span < 20:
                        continue
                    if abs(ha - hb) > 1.0 * a:
                        continue
                    seg = l[ia:ib + 1]
                    depth = min(ha, hb) - seg.min()
                    where = int(np.argmin(seg)) / span
                    if depth >= 3 * a and 0.25 <= where <= 0.75 and h[ia + 1:ib].max(initial=-np.inf) <= max(ha, hb):
                        rim = max(ha, hb)
                        if l[ib + 1:t + 1].min(initial=np.inf) >= hb - 0.5 * depth and up_cross(rim, rim):
                            emit("cup_handle", t, ib, 1)
                    break                                      # only the nearest candidate for the left rim

        # ── rounding bottom: a U over the last 60 candles, then a close above where it started ──
        W = 60
        if t >= W + 5:
            rim = c[t - W:t - W + 5].max()
            if c[t] > rim and c[t - 1] <= rim:
                seg = c[t - W:t]
                x = np.arange(W, dtype=float)
                q2, q1, q0 = np.polyfit(x, seg, 2)
                if q2 > 0:
                    vertex = -q1 / (2 * q2)
                    fitv = q2 * x * x + q1 * x + q0
                    ss_res, ss_tot = ((seg - fitv) ** 2).sum(), ((seg - seg.mean()) ** 2).sum()
                    depth = rim - seg.min()
                    if 0.3 * W <= vertex <= 0.7 * W and depth >= 3 * a and ss_tot > 0 and 1 - ss_res / ss_tot >= 0.5:
                        emit("rounding_bottom", t, t // 20, 1)

        # ── line patterns from the last 3 highs and the last 3 lows ──
        if len(H) >= 3 and len(L) >= 3:
            h3, l3 = H[-3:], L[-3:]
            start = min(h3[0][0], l3[0][0])
            if t - max(h3[-1][0], l3[-1][0]) > 30 or t - start > window:
                continue
            sh, bh = fit(h3)
            sl, bl = fit(l3)
            up_t, up_p = sh * t + bh, sh * (t - 1) + bh
            lo_t, lo_p = sl * t + bl, sl * (t - 1) + bl
            w_start, w_now = (sh - sl) * start + (bh - bl), up_t - lo_t
            if w_now <= 0 or w_start <= 0:
                continue
            sh_a, sl_a = sh / a, sl / a
            pole = (c[start] - c[max(0, start - 12)]) / a
            key = max(h3[-1][0], l3[-1][0])
            broke_up, broke_dn = up_cross(up_t, up_p), dn_cross(lo_t, lo_p)
            green, red = c[t] > o[t], c[t] < o[t]
            if sh_a < -0.01 and sl_a > 0.01 and w_now < 0.75 * w_start and abs(pole) < 3:
                if broke_up:
                    emit("sym_triangle", t, key, 1)
                elif broke_dn:
                    emit("sym_triangle", t, key, -1)
            elif abs(sh_a) < 0.01 and abs(sl_a) < 0.01 and w_now >= 2 * a:
                if broke_up:
                    emit("rectangle", t, key, 1)
                elif broke_dn:
                    emit("rectangle", t, key, -1)
            elif abs(sh_a - sl_a) < 0.01 and w_now >= 2 * a and abs(pole) < 3:
                if sh_a > 0.015 and sl_a > 0.015 and l[t] <= lo_t + 0.2 * a and c[t] > lo_t and green:
                    emit("channel", t, t // 8, 1)              # bounce off the floor of a rising channel
                elif sh_a < -0.015 and sl_a < -0.015 and h[t] >= up_t - 0.2 * a and c[t] < up_t and red:
                    emit("channel", t, t // 8, -1)             # rejection at the ceiling of a falling channel
            elif sh_a > 0.01 and sl_a < -0.01 and w_now > 1.3 * w_start:
                if h[t] >= up_t - 0.2 * a and c[t] < up_t and red:
                    emit("broadening", t, t // 8, -1)
                elif l[t] <= lo_t + 0.2 * a and c[t] > lo_t and green:
                    emit("broadening", t, t // 8, 1)
    return pd.DataFrame(out, index=df.index)


def inputs(df: pd.DataFrame) -> pd.DataFrame:
    """The eight as model inputs: each signal held for 6 candles (the same as the twelve older chart patterns)."""
    S = detect(df)
    held = {}
    for name in NAMES:
        s = S[name].astype(float).replace(0, np.nan).ffill(limit=HOLD - 1).fillna(0)
        held[f"pat_{name}"] = s
    return pd.DataFrame(held, index=df.index).astype("float32")
