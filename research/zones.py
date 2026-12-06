"""Automatic support / resistance ZONES + a RANGE (sideways box) filter, backtested.

    python -m research.zones                                         (GOLD · 1h and 15m; gold history is on your Mac)
    python -m research.zones --timeframes 1h --picture gold_zones.png
    python -m research.zones --timeframes 1h --stress                (the 100-situation test of the chosen versions)
    python -m research.zones --markets BTC ETH SOL XRP               (other markets, only for comparison)

What the code draws by itself (nothing peeks ahead: a turning point is only known K candles after it happened):

  ZONES     Every BIG swing high makes a thin zone from the top of that candle's BODY to the top of its WICK; every
            big swing low a zone from the bottom of its wick to the bottom of its body (at most half a normal candle
            thick, like a band drawn by hand across the wick tops).
            Zones that overlap are merged and count as "touched twice".
            Role reversal: a zone works from both sides. Price under it → it is resistance. Price above it →
            it is support. A zone is dropped after price has crossed it 4 times, or when price has not come
            back to it for 600 candles.

  RANGE     A sideways box: the last W candles all fit inside a box only H normal candles high.
            The box stays until a candle CLOSES outside it. While price is inside a box: no trade.
            Tried: 20 candles inside 3 normal candles (tight), 20 inside 4, 30 inside 4.

  SIGNAL    (as in Rahul's chart examples) Price comes UP to a zone: 6 candles earlier it closed below it.
            An indecision candle (small body, any colour) then forms AT the zone: inside it, poking through it, or
            sitting just above it after a false break-out (up to half a normal candle above) → SELL.
            Mirror image when price comes DOWN to a zone → BUY. So a broken support that price climbs back to is
            resistance, without any extra rule.
            Entry, three ways (all are tried): the next candle's open · only after the next candle closes the right
            colour (red for a sell) · only after it closes beyond the indecision candle.
            Stop beyond the highest wick of the last 3 candles + a small buffer (the top of the push into the zone).
            Target 1:3 on 1 hour, 1:2 on shorter candles. One trade at a time. Real costs both ways.

Honest selection: every combination of settings is tried, the best are CHOSEN on 2015–2024 only, and only then
shown on 2025 and 2026. "avg R" = average result per trade in units of risk after costs.
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import pandas as pd

from engine.markets import get_market
from . import features, store
from .league import RESULTS
from .user_strategies import BUFFER, MAX_BARS, PERIODS, setups, summarise

MAX_AGE, MAX_CROSS, THICK, THIN, POKE, APPROACH, STOP_LOOK = 600, 4, 0.5, 0.15, 0.5, 6, 3


def simulate(df: pd.DataFrame, sig_idx: np.ndarray, side: int, R: float, cost: float, atr: np.ndarray, entry_rule: str) -> pd.DataFrame:
    """entry_rule: "next" = next candle's open · "colour" = after the next candle closes red (sell) / green (buy) ·
    "break" = after the next candle closes beyond the signal candle."""
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    n, free_from, rows = len(df), 0, []
    for i in sig_idx:
        e = i + 1
        if entry_rule != "next":
            if i + 2 >= n:
                continue
            nxt = i + 1
            ok = ((c[nxt] < o[nxt]) if side == -1 else (c[nxt] > o[nxt])) if entry_rule == "colour" else \
                 ((c[nxt] < l[i]) if side == -1 else (c[nxt] > h[i]))
            if not ok:
                continue
            e = i + 2
        if e >= n or e < free_from:
            continue
        entry = o[e]
        a0 = max(0, i - STOP_LOOK + 1)
        stop = h[a0:e].max() + BUFFER * atr[i] if side == -1 else l[a0:e].min() - BUFFER * atr[i]
        risk = (stop - entry) if side == -1 else (entry - stop)
        if not risk > 0:
            continue
        target = entry - R * risk if side == -1 else entry + R * risk
        end = min(n, e + MAX_BARS)
        hh, ll = h[e:end], l[e:end]
        hs = np.flatnonzero(hh >= stop) if side == -1 else np.flatnonzero(ll <= stop)
        ht = np.flatnonzero(ll <= target) if side == -1 else np.flatnonzero(hh >= target)
        s_, t_ = (hs[0] if len(hs) else 10 ** 9), (ht[0] if len(ht) else 10 ** 9)
        if s_ <= t_ and s_ < 10 ** 9:
            exit_px, x = stop, e + s_
        elif t_ < 10 ** 9:
            exit_px, x = target, e + t_
        else:
            x = end - 1
            exit_px = c[x]
        gross = ((entry - exit_px) if side == -1 else (exit_px - entry)) / risk
        rows.append((df.index[e], gross - 2 * cost * entry / risk, gross))
        free_from = x + 1
    return pd.DataFrame(rows, columns=["time", "r", "gross"])


def swing_points(h: np.ndarray, l: np.ndarray, K: int) -> tuple[np.ndarray, np.ndarray]:
    """True where candle j is the highest (lowest) of the K candles on each side."""
    hs, ls = pd.Series(h), pd.Series(l)
    win = 2 * K + 1
    return ((hs.rolling(win, center=True).max() == hs).fillna(False).to_numpy(),
            (ls.rolling(win, center=True).min() == ls).fillna(False).to_numpy())


def find_zones(df: pd.DataFrame, atr: np.ndarray, K: int, keep: bool = False, feat: dict | None = None):
    """Walk through the candles once. Returns for every candle: touched a zone as resistance / as support, and how
    many turning points that zone has. With keep=True also every zone as (from, to, low, high, touches) for a picture."""
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    n = len(df)
    top, bot = np.maximum(o, c), np.minimum(o, c)
    is_hi, is_lo = swing_points(h, l, K)
    res, sup = np.zeros(n, np.int16), np.zeros(n, np.int16)
    zones: list[list] = []                    # [low, high, touches, crossings, side of the last close, last used, born]
    done = []
    if feat is not None:                      # for a model: how far the nearest zone above / below is, and how strong
        feat.update(up=np.full(n, 20.0), down=np.full(n, 20.0), str_up=np.zeros(n), str_down=np.zeros(n), inside=np.zeros(n))
    for i in range(2 * K, n):
        a = atr[i]
        if not np.isfinite(a) or a <= 0:
            continue
        j = i - K                             # this turning point is known only now
        new = []
        if is_hi[j]:
            new.append([max(top[j], h[j] - THICK * atr[j]), h[j]])
        if is_lo[j]:
            new.append([l[j], min(bot[j], l[j] + THICK * atr[j])])
        for lo, hi in new:
            if hi - lo < THIN * a:
                mid = (lo + hi) / 2; lo, hi = mid - THIN * a / 2, mid + THIN * a / 2
            for z in zones:
                if lo <= z[1] and hi >= z[0]:                 # overlaps an existing zone → same zone, stronger
                    z[0], z[1] = min(z[0], lo), max(z[1], hi)
                    if z[1] - z[0] > 1.5 * THICK * a:          # never let a merged zone grow fat
                        mid = (z[0] + z[1]) / 2; z[0], z[1] = mid - 0.75 * THICK * a, mid + 0.75 * THICK * a
                    z[2] += 1; z[5] = i
                    break
            else:
                zones.append([lo, hi, 1, 0, 0, i, i])
        alive = []
        for z in zones:
            if h[i] >= z[0] and l[i] <= z[1]:
                z[5] = i                                       # price is at the zone: it is still in play
            side = 1 if c[i] > z[1] else -1 if c[i] < z[0] else 0
            if side and z[4] and side != z[4]:
                z[3] += 1                                      # a close went from one side to the other
            if side:
                z[4] = side
            if z[3] >= MAX_CROSS or i - z[5] > MAX_AGE:
                if keep:
                    done.append((z[6], i, z[0], z[1], z[2]))
                continue
            alive.append(z)
            if feat is not None:
                if z[0] > c[i]:
                    d = (z[0] - c[i]) / a
                    if d < feat["up"][i]:
                        feat["up"][i], feat["str_up"][i] = d, z[2]
                elif z[1] < c[i]:
                    d = (c[i] - z[1]) / a
                    if d < feat["down"][i]:
                        feat["down"][i], feat["str_down"][i] = d, z[2]
                else:
                    feat["inside"][i] = max(feat["inside"][i], z[2])
            if z[6] == i:
                continue                                       # born on this candle: usable from the next one
            before = c[i - APPROACH]                           # where price was a few candles ago
            if before < z[0] and h[i] >= z[0] and c[i] <= z[1] + POKE * a and l[i] <= z[1]:
                res[i] = max(res[i], z[2])                     # came UP to it: at / in / just above the zone
            if before > z[1] and l[i] <= z[1] and c[i] >= z[0] - POKE * a and h[i] >= z[0]:
                sup[i] = max(sup[i], z[2])                     # came DOWN to it
        zones = alive
    if keep:
        done += [(z[6], n - 1, z[0], z[1], z[2]) for z in zones]
    return res, sup, done


def find_ranges(df: pd.DataFrame, atr: np.ndarray, W: int, H: float, keep: bool = False):
    """inside[i] = at the close of candle i price is inside a sideways box."""
    h, l, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    hi = pd.Series(h).rolling(W).max().to_numpy()
    lo = pd.Series(l).rolling(W).min().to_numpy()
    n = len(df)
    inside = np.zeros(n, bool)
    boxes, box = [], None
    for i in range(W, n):
        a = atr[i]
        if not np.isfinite(a):
            continue
        if box is None:
            if hi[i] - lo[i] <= H * a:
                box = [i - W + 1, lo[i], hi[i]]
                if keep and boxes and boxes[-1][1] > box[0]:
                    box[0] = boxes[-1][1]                      # never draw over the previous box
        elif c[i] > box[2] + 0.25 * a or c[i] < box[1] - 0.25 * a:      # closed outside: the range is over
            if keep:
                boxes.append((box[0], i, box[1], box[2]))
            box = None
        if box is not None:
            inside[i] = True
    if keep and box is not None:
        boxes.append((box[0], n - 1, box[1], box[2]))
    return inside, boxes


RANGES = {"no range filter": None, "range: 20 candles ≤ 3": (20, 3.0), "range: 20 candles ≤ 4": (20, 4.0),
          "range: 30 candles ≤ 4": (30, 4.0)}


def run(markets: list[str], tf: str) -> list[dict]:
    R = 3.0 if tf == "1h" else 2.0
    data = {}
    for code in markets:
        df = features.candles(store.load_prices(code), tf)
        m = get_market(code)
        st = setups(df, "structure")
        atr = st["atr"].to_numpy()
        o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        rng = h - l
        indecision = (rng >= 0.5 * atr) & (np.abs(c - o) <= 0.3 * rng) & np.isfinite(atr)
        d = {"df": df, "atr": atr, "trend": st["trend"].to_numpy(), "ind": indecision, "cost": (m.fee_bps + m.slippage_bps) / 10_000,
             "zones": {K: find_zones(df, atr, K)[:2] for K in (10, 20, 40)},
             "range": {name: (find_ranges(df, atr, *p)[0] if p else np.zeros(len(df), bool)) for name, p in RANGES.items()}}
        data[code] = d
        share = {k: f"{v.mean():.0%}" for k, v in d["range"].items() if k != "no range filter"}
        print(f"   {code} {tf}: zones and ranges ready · time spent inside a range: {share}", flush=True)
    years = {code: max(1e-9, (d["df"].index[-1] - d["df"].index[0]).days / 365.25) for code, d in data.items()}
    results = []
    for K, touches, rname, trend, (side, sname), confirm in itertools.product(
            (10, 20, 40), (1, 2), RANGES, (False, True), ((-1, "SELL"), (1, "BUY")), ("next", "colour", "break")):
        allt = []
        for d in data.values():
            res, sup = d["zones"][K]
            mask = d["ind"] & ((res if side == -1 else sup) >= touches) & ~d["range"][rname]
            if trend:
                mask = mask & (d["trend"] == side)
            allt.append(simulate(d["df"], np.flatnonzero(mask), side, R, d["cost"], d["atr"], confirm))
        results.append({"timeframe": tf, "swing": K, "touches": touches, "range": rname, "trend": trend, "side": sname,
                        "confirm": confirm, "result": summarise(pd.concat(allt))})
    base = PERIODS[0][0]
    per_year = lambda r: r["result"][base]["trades"] / max(1e-9, sum(min(y, 10.0) for y in years.values()) / len(years)) / len(years)

    def line(x):
        r = x["result"]
        return " | ".join(f"{p[0]}: {r[p[0]]['trades']} trades, " + (f"{r[p[0]]['win']:.0%} right, {r[p[0]]['avg_r']:+.2f} "
                          f"({r[p[0]]['avg_r_before_costs']:+.2f})" if r[p[0]]["trades"] else "—") for p in PERIODS)

    ENTRY = {"next": "next candle", "colour": "after a red / green candle", "break": "after a close beyond the candle"}
    print(f"\n📦 The plain version · {', '.join(markets)} · {tf} · target 1:{R:g} · swings of 20 candles, any zone, "
          f"no trend rule · avg R after costs (before costs)")
    for sname in ("SELL", "BUY"):
        for confirm in ENTRY:
            for rname in ("no range filter", "range: 20 candles ≤ 3"):
                x = next(r for r in results if r["swing"] == 20 and r["touches"] == 1 and r["range"] == rname and not r["trend"]
                         and r["side"] == sname and r["confirm"] == confirm)
                print(f"   {sname:<5}{ENTRY[confirm]:<33}{rname:<24}{line(x)}")
    chosen = sorted([x for x in results if x["result"][base]["trades"] >= 100 and x["result"][base]["avg_r"] > 0],
                    key=lambda x: -x["result"][base]["avg_r"])
    print(f"\n🏁 {len(results)} combinations tried · {len(chosen)} made money after costs on {base} with ≥ 100 trades")
    passed = 0
    for x in chosen[:15]:
        r = x["result"]
        ok = all(r[p[0]]["trades"] >= 10 and r[p[0]]["avg_r"] > 0 for p in PERIODS[1:])
        passed += ok
        what = (f"{x['side']} · swings of {x['swing']} · zone touched ≥ {x['touches']}× · {x['range']} · "
                f"{'with the trend' if x['trend'] else 'any trend'} · enter: {ENTRY[x['confirm']]}")
        print(f"   {'✅' if ok else '❌'} {what}\n        {line(x)} · about {per_year(x):.0f} trades a year per market", flush=True)
    if chosen:
        print(f"   → {passed} of the best {min(15, len(chosen))} also made money in BOTH 2025 and 2026")
    else:
        best = sorted([x for x in results if x["result"][base]["trades"] >= 100], key=lambda x: -x["result"][base]["avg_r"])[:5]
        print("   The 5 least bad:")
        for x in best:
            print(f"   {x['side']} · swings {x['swing']} · ≥ {x['touches']}× · {x['range']} · "
                  f"{'trend' if x['trend'] else 'any'} · enter: {ENTRY[x['confirm']]}\n        {line(x)}")
    return results


def picture(code: str, tf: str, path: str, bars: int = 260, K: int = 20, rng: tuple = (20, 3.0)) -> None:
    """The last `bars` candles with the zones (orange) and ranges (grey) the code found."""
    try:
        import matplotlib
    except ImportError:
        raise SystemExit("The picture needs one extra package. Run:  pip install matplotlib   and then this command again.")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    df = features.candles(store.load_prices(code), tf).iloc[-(bars + MAX_AGE + 2 * K):]
    atr = setups(df, "structure")["atr"].to_numpy()
    res, sup, zones = find_zones(df, atr, K, keep=True)
    inside, boxes = find_ranges(df, atr, *rng, keep=True)
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    n, s = len(df), len(df) - bars
    ind = ((h - l) >= 0.5 * atr) & (np.abs(c - o) <= 0.3 * (h - l))
    fig, ax = plt.subplots(figsize=(17, 8.5), dpi=120)
    for a, b, lo, hi in boxes:
        if b >= s:
            ax.add_patch(Rectangle((max(a, s) - .5, lo), b - max(a, s) + 1, hi - lo, color="#6b7280", alpha=0.16, lw=0))
    for a, b, lo, hi, t in zones:
        if b >= s and hi >= l[s:].min() and lo <= h[s:].max():
            ax.add_patch(Rectangle((max(a, s) - .5, lo), b - max(a, s) + 1, hi - lo, color="#f59e0b", alpha=0.20 + 0.1 * min(t, 3), lw=0))
    for i in range(s, n):
        col = "#16a34a" if c[i] >= o[i] else "#dc2626"
        ax.plot([i, i], [l[i], h[i]], color=col, lw=0.8)
        ax.add_patch(Rectangle((i - .35, min(o[i], c[i])), .7, max(abs(c[i] - o[i]), 1e-9), color=col, lw=0))
        if ind[i] and res[i] and not inside[i]:
            ax.annotate("▼", (i, h[i]), ha="center", va="bottom", color="#b91c1c", fontsize=11)
        if ind[i] and sup[i] and not inside[i]:
            ax.annotate("▲", (i, l[i]), ha="center", va="top", color="#15803d", fontsize=11)
    ax.set_xlim(s - 1, n + 2); ax.set_ylim(l[s:].min() - atr[-1], h[s:].max() + atr[-1])
    step = max(1, bars // 10)
    ax.set_xticks(range(s, n, step)); ax.set_xticklabels([df.index[i].strftime("%d %b %H:%M") for i in range(s, n, step)], fontsize=8)
    ax.set_title(f"{code} · {tf} · orange = support / resistance zones found by the code (darker = touched more often) · "
                 f"grey = sideways range (no trades inside)\n▼ sell signal, ▲ buy signal (indecision candle at a zone, outside a range)",
                 fontsize=11)
    ax.grid(alpha=0.2)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    print(f"🖼️  saved {path}")


# ── the versions that came out of the gold 1-hour backtest (chosen on 2015–2024, checked on 2025 and 2026) ──────────
VERSIONS = {
    "A": {"name": "BUY at a major support zone, with the up-trend, outside a tight range, next candle",
          "K": 40, "touches": 1, "range": (20, 3.0), "trend": True, "side": 1, "entry": "next"},
    "B": {"name": "BUY at a support zone, outside a range, after a green candle",
          "K": 20, "touches": 1, "range": (20, 4.0), "trend": False, "side": 1, "entry": "colour"},
    "C": {"name": "SELL at a resistance zone touched twice, outside a range, after a red candle",
          "K": 20, "touches": 2, "range": (30, 4.0), "trend": False, "side": -1, "entry": "colour"},
    # Added AFTER the first 100-situation test showed all three lose in FLAT markets. Rahul's rule 1 says "trending
    # market only", so this is his rule, but it was added with hindsight: only new trades can confirm it.
    "D": {"name": "A, and the market must not be flat", "K": 40, "touches": 1, "range": (20, 3.0), "trend": True,
          "side": 1, "entry": "next", "not_flat": True},
    "E": {"name": "B, and the market must not be flat", "K": 20, "touches": 1, "range": (20, 4.0), "trend": False,
          "side": 1, "entry": "colour", "not_flat": True},
    "F": {"name": "C, and the market must not be flat", "K": 20, "touches": 2, "range": (30, 4.0), "trend": False,
          "side": -1, "entry": "colour", "not_flat": True},
}


def not_flat(df: pd.DataFrame, atr: np.ndarray) -> np.ndarray:
    """The EMA 50 is clearly rising or falling: its 5-candle slope is steeper than the flattest third of the last
    2,000 candles (only the past is used)."""
    ema = df["close"].ewm(span=50, adjust=False).mean()
    slope = ((ema - ema.shift(5)) / pd.Series(atr, index=df.index)).abs()
    return (slope >= slope.rolling(2000, min_periods=300).quantile(1 / 3).shift(1)).fillna(False).to_numpy()


def version_trades(df: pd.DataFrame, v: dict, R: float, cost: float) -> pd.DataFrame:
    st = setups(df, "structure")
    atr = st["atr"].to_numpy()
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    ind = ((h - l) >= 0.5 * atr) & (np.abs(c - o) <= 0.3 * (h - l)) & np.isfinite(atr)
    res, sup, _ = find_zones(df, atr, v["K"])
    inside = find_ranges(df, atr, *v["range"])[0] if v["range"] else np.zeros(len(df), bool)
    mask = ind & ((res if v["side"] == -1 else sup) >= v["touches"]) & ~inside
    if v["trend"]:
        mask &= st["trend"].to_numpy() == v["side"]
    if v.get("not_flat"):
        mask &= not_flat(df, atr)
    return simulate(df, np.flatnonzero(mask), v["side"], R, cost, atr, v["entry"])


def stress(code: str, tf: str, need: float = 80.0, min_trades: int = 10) -> list[dict]:
    """🧪 The 100-situation test for the chosen versions, over the WHOLE history (these versions trade too rarely
    for a 2025-only test): each year, weekday, session, 2-hour block, calm / normal / wild market, falling / flat /
    rising market, quiet / busy volume, trend × volatility, and random 6-month windows up to 100 situations.
    A situation counts with ≥ 10 trades and is WON if those trades together made money after costs.
    PASS = won ≥ 80% of the situations that count AND made money overall AND made money since January 2025."""
    from .strategy_stress import market_state
    df = features.candles(store.load_prices(code), tf)
    m = get_market(code)
    cost, R = (m.fee_bps + m.slippage_bps) / 10_000, (3.0 if tf == "1h" else 2.0)
    X = market_state(df)
    idx = df.index
    sits: list[tuple[str, np.ndarray]] = [(f"year {y}", np.asarray(idx.year == y)) for y in sorted(set(idx.year))]
    sits += [(f"weekday {n}", np.asarray(idx.dayofweek == d)) for d, n in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri"])]
    hr = idx.hour
    sits += [(f"session {n}", np.asarray((hr >= a) & (hr < b))) for n, a, b in
             [("Asia", 0, 7), ("London", 7, 12), ("London+NY", 12, 16), ("New York", 16, 21), ("late", 21, 24)]]
    sits += [(f"hours {a:02d}-{a + 2:02d} UTC", np.asarray((hr >= a) & (hr < a + 2))) for a in range(0, 24, 2)]
    vol, tr = X["atr_pct"].rank(pct=True).to_numpy(), X["slope_ema50"].rank(pct=True).to_numpy()
    vols = {"calm": vol < 1 / 3, "normal": (vol >= 1 / 3) & (vol < 2 / 3), "wild": vol >= 2 / 3}
    trs = {"falling": tr < 1 / 3, "flat": (tr >= 1 / 3) & (tr < 2 / 3), "rising": tr >= 2 / 3}
    sits += [(f"{k} market", x) for k, x in vols.items()] + [(f"{k} market", x) for k, x in trs.items()]
    vz = X["vol_z"].to_numpy()
    sits += [("quiet volume", vz <= 0), ("busy volume", vz > 0)]
    sits += [(f"{a} + {b}", x & y) for a, x in trs.items() for b, y in vols.items()]
    rng = np.random.default_rng(7)
    span = (idx[-1] - pd.Timedelta(days=183) - idx[0]).total_seconds()
    while len(sits) < 100 and span > 0:
        a = idx[0] + pd.Timedelta(seconds=float(rng.uniform(0, span)))
        sits.append((f"random 6 months from {a:%b %Y}", np.asarray((idx >= a) & (idx < a + pd.Timedelta(days=183)))))
    out = []
    print(f"\n🧪 100-situation test · {code} · {tf} · target 1:{R:g} · whole history · results in units of risk, after costs")
    for key, v in VERSIONS.items():
        t = version_trades(df, v, R, cost)
        pos = idx.get_indexer(pd.DatetimeIndex(t["time"]))
        r = t["r"].to_numpy()
        rows = []
        for name, mask in sits[:100]:
            sel = r[mask[pos]]
            rows.append({"situation": name, "trades": int(len(sel)), "total_r": float(sel.sum()),
                         "counts": len(sel) >= min_trades, "won": bool(len(sel) >= min_trades and sel.sum() > 0)})
        counted = [x for x in rows if x["counts"]]
        won = sum(x["won"] for x in counted)
        pct = 100 * won / len(counted) if counted else 0.0
        recent = r[(t["time"] >= pd.Timestamp("2025-01-01", tz="UTC")).to_numpy()]
        ok = bool(counted and pct >= need and r.sum() > 0 and recent.sum() > 0)
        # the worst run of losses in a row and the deepest dip, so the risk is visible too
        streak = worst = 0
        for x in r:
            streak = streak + 1 if x < 0 else 0
            worst = max(worst, streak)
        eq = np.cumsum(r)
        dip = float((np.maximum.accumulate(eq) - eq).max()) if len(eq) else 0.0
        print(f"{'✅ PASS' if ok else '❌ FAIL'}  {key}: {v['name']}\n"
              f"        made money in {won} of {len(counted)} situations ({pct:.0f}%, need {need:.0f}%) · "
              f"{len(r)} trades · total {r.sum():+.1f} · since Jan 2025: {len(recent)} trades, {recent.sum():+.1f}\n"
              f"        right {np.mean(t['gross'] > 0) if len(t) else 0:.0%} · longest losing run {worst} trades · "
              f"deepest dip {dip:.1f} (in units of risk)", flush=True)
        lost = sorted([x for x in counted if not x["won"]], key=lambda x: x["total_r"])[:6]
        if lost:
            print("        lost in: " + " · ".join(f"{x['situation']} ({x['total_r']:+.1f}, {x['trades']} trades)" for x in lost))
        out.append({"version": key, "name": v["name"], "market": code, "timeframe": tf, "trades": int(len(r)),
                    "total_r": float(r.sum()), "won": won, "counted": len(counted), "verdict": "PASS" if ok else "FAIL",
                    "longest_losing_run": worst, "deepest_dip_r": dip, "rows": rows})
    return out


def live(df: pd.DataFrame, timeframe: str) -> dict:
    """For the app: the zones and ranges the code finds on the chart's candles, and the signals of versions B (buy)
    and C (sell) with entry, stop, target and how each ended. `df` = closed candles only."""
    n = len(df)
    if n < 120:
        return {"signals": [], "zones": [], "ranges": []}
    R = 3.0 if timeframe == "1h" else 2.0
    st = setups(df, "structure")
    atr = st["atr"].to_numpy()
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    ind = ((h - l) >= 0.5 * atr) & (np.abs(c - o) <= 0.3 * (h - l)) & np.isfinite(atr)
    res, sup, zs = find_zones(df, atr, 20, keep=True)
    inside, boxes = find_ranges(df, atr, 20, 4.0, keep=True)
    ts = [int(t.timestamp()) for t in df.index]
    step = ts[1] - ts[0]
    side = np.zeros(n, int)
    side[ind & (sup >= 1) & ~inside] = 1
    side[ind & (res >= 2) & ~inside & (side == 0)] = -1
    free_from, out = 0, []
    for i in np.flatnonzero(side):
        if i < free_from:
            continue
        sd = int(side[i])
        if i + 1 < n and not ((c[i + 1] < o[i + 1]) if sd == -1 else (c[i + 1] > o[i + 1])):
            continue                                       # the next candle was the wrong colour: no trade
        waiting = i + 1 >= n                               # the confirming candle has not closed yet
        pending = i + 2 >= n                               # no entry candle yet
        e = min(i + 2, n - 1)
        entry = float(c[-1]) if pending else float(o[e])
        a0 = max(0, i - STOP_LOOK + 1)
        stop = float(h[a0:min(i + 2, n)].max() + BUFFER * atr[i]) if sd == -1 else float(l[a0:min(i + 2, n)].min() - BUFFER * atr[i])
        risk = (stop - entry) if sd == -1 else (entry - stop)
        if not risk > 0:
            continue
        target = entry - R * risk if sd == -1 else entry + R * risk
        how, x = "open", n - 1
        if not pending:
            hs = np.flatnonzero(h[e:] >= stop) if sd == -1 else np.flatnonzero(l[e:] <= stop)
            ht = np.flatnonzero(l[e:] <= target) if sd == -1 else np.flatnonzero(h[e:] >= target)
            a, b = (hs[0] if len(hs) else 10 ** 9), (ht[0] if len(ht) else 10 ** 9)
            if a <= b and a < 10 ** 9:
                how, x = "stop", e + a
            elif b < 10 ** 9:
                how, x = "target", e + b
        exit_px = stop if how == "stop" else target if how == "target" else float(c[-1])
        out.append({"time": ts[i] + (step if waiting else 2 * step) if pending else ts[e], "signal_time": ts[i],
                    "action": "SELL" if sd == -1 else "BUY", "price": entry, "stop": stop, "target": target, "rr": R,
                    "pending": bool(pending), "waiting": bool(waiting), "confirmed": bool(not waiting),
                    "exit_time": ts[x], "exit_how": how, "exit_pct": float(sd * (exit_px - entry) / entry * 100),
                    "window_candles": int(max(1, x - i)), "proven": sd == 1})
        free_from = n if how == "open" else x + 1
    first = max(0, n - 500)
    lo_v, hi_v = float(l[first:].min()), float(h[first:].max())
    zones = [{"from": ts[max(a, first)], "to": ts[b] + (40 * step if b >= n - 1 else 0), "low": float(lo), "high": float(hi),
              "touches": int(t), "active": bool(b >= n - 1)}
             for a, b, lo, hi, t in zs if b >= first and hi >= lo_v and lo <= hi_v]
    ranges = [{"from": ts[max(a, first)], "to": ts[b], "low": float(lo), "high": float(hi), "active": bool(b >= n - 1 and inside[-1])}
              for a, b, lo, hi in boxes if b >= first]
    return {"signals": out, "zones": zones, "ranges": ranges, "in_range": bool(inside[-1])}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--markets", nargs="+", default=["GOLD"])        # this strategy is for gold
    ap.add_argument("--timeframes", nargs="+", default=["1h", "15m"])
    ap.add_argument("--picture", help="only save a picture of the zones and ranges on the latest candles to this file")
    ap.add_argument("--stress", action="store_true", help="run the 100-situation test on the chosen versions")
    a = ap.parse_args()
    mk = [m.upper() for m in a.markets if (store.PRICES / f"{m.upper()}_5m.parquet").exists()]
    if not mk:
        raise SystemExit(f"No price history here for {', '.join(a.markets)}. Gold history is on your Mac: run it there.")
    if a.picture:
        picture(mk[0], a.timeframes[0], a.picture)
    elif a.stress:
        out = []
        for tf in a.timeframes:
            for code in mk:
                out += stress(code, tf)
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / f"zones_stress_{'-'.join(mk)}.json").write_text(json.dumps(out, indent=1, default=float))
    else:
        out = []
        for tf in a.timeframes:
            out += run(mk, tf)
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / f"zones_{'-'.join(mk)}.json").write_text(json.dumps(out, indent=1, default=float))
