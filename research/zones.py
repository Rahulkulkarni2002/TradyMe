"""Automatic support / resistance ZONES + a RANGE (sideways box) filter, backtested.

    python -m research.zones                                         (GOLD · 1h and 15m; gold history is on your Mac)
    python -m research.zones --timeframes 1h --picture gold_zones.png
    python -m research.zones --markets BTC ETH SOL XRP               (other markets, only for comparison)

What the code draws by itself (nothing peeks ahead: a turning point is only known K candles after it happened):

  ZONES     Every swing high makes a zone from the top of that candle's BODY to the top of its WICK; every swing
            low a zone from the bottom of its wick to the bottom of its body (at most 1 normal candle thick).
            Zones that overlap are merged and count as "touched twice".
            Role reversal: a zone works from both sides. Price under it → it is resistance. Price above it →
            it is support. A zone is dropped after price has crossed it 3 times, or after 600 candles.

  RANGE     A sideways box: the last W candles all fit inside a box only H normal candles high.
            The box stays until a candle CLOSES outside it. While price is inside a box: no trade.

  SIGNAL    Indecision candle (small body, any colour) whose wick goes into a zone from below and whose body
            stays under the zone's top → SELL. Mirror image from above → BUY.
            Entry at the next candle's open ("the second candle"), stop beyond the wick + a small buffer,
            target 1:3 on 1 hour, 1:2 on shorter candles. One trade at a time. Real costs both ways.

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
from .user_strategies import PERIODS, setups, simulate, summarise

MAX_AGE, MAX_CROSS, THICK, THIN, POKE = 600, 3, 1.0, 0.15, 1.0


def swing_points(h: np.ndarray, l: np.ndarray, K: int) -> tuple[np.ndarray, np.ndarray]:
    """True where candle j is the highest (lowest) of the K candles on each side."""
    hs, ls = pd.Series(h), pd.Series(l)
    win = 2 * K + 1
    return ((hs.rolling(win, center=True).max() == hs).fillna(False).to_numpy(),
            (ls.rolling(win, center=True).min() == ls).fillna(False).to_numpy())


def find_zones(df: pd.DataFrame, atr: np.ndarray, K: int, keep: bool = False):
    """Walk through the candles once. Returns for every candle: touched a zone as resistance / as support, and how
    many turning points that zone has. With keep=True also every zone as (from, to, low, high, touches) for a picture."""
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    n = len(df)
    top, bot = np.maximum(o, c), np.minimum(o, c)
    is_hi, is_lo = swing_points(h, l, K)
    res, sup = np.zeros(n, np.int16), np.zeros(n, np.int16)
    zones: list[list] = []                    # [low, high, touches, crossings, side of the last close, last used, born]
    done = []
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
            if z[6] == i:
                continue                                       # born on this candle: usable from the next one
            if h[i] >= z[0] and top[i] <= z[1] and h[i] <= z[1] + POKE * a and l[i] < z[0]:
                res[i] = max(res[i], z[2])                     # came up into it from below
            if l[i] <= z[1] and bot[i] >= z[0] and l[i] >= z[0] - POKE * a and h[i] > z[1]:
                sup[i] = max(sup[i], z[2])                     # came down into it from above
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
        elif c[i] > box[2] + 0.25 * a or c[i] < box[1] - 0.25 * a:      # closed outside: the range is over
            if keep:
                boxes.append((box[0], i, box[1], box[2]))
            box = None
        if box is not None:
            inside[i] = True
    if keep and box is not None:
        boxes.append((box[0], n - 1, box[1], box[2]))
    return inside, boxes


RANGES = {"no range filter": None, "range: 20 candles ≤ 4": (20, 4.0), "range: 20 candles ≤ 5": (20, 5.0),
          "range: 30 candles ≤ 6": (30, 6.0)}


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
        d = {"df": df, "trend": st["trend"].to_numpy(), "ind": indecision, "cost": (m.fee_bps + m.slippage_bps) / 10_000,
             "zones": {K: find_zones(df, atr, K)[:2] for K in (5, 10, 20)},
             "range": {name: (find_ranges(df, atr, *p)[0] if p else np.zeros(len(df), bool)) for name, p in RANGES.items()}}
        data[code] = d
        share = {k: f"{v.mean():.0%}" for k, v in d["range"].items() if k != "no range filter"}
        print(f"   {code} {tf}: zones and ranges ready · time spent inside a range: {share}", flush=True)
    years = {code: max(1e-9, (d["df"].index[-1] - d["df"].index[0]).days / 365.25) for code, d in data.items()}
    results = []
    for K, touches, rname, trend, (side, sname), confirm in itertools.product(
            (5, 10, 20), (1, 2), RANGES, (False, True), ((-1, "SELL"), (1, "BUY")), (False, True)):
        allt = []
        for d in data.values():
            res, sup = d["zones"][K]
            mask = d["ind"] & ((res if side == -1 else sup) >= touches) & ~d["range"][rname]
            if trend:
                mask = mask & (d["trend"] == side)
            allt.append(simulate(d["df"], np.flatnonzero(mask), side, R, d["cost"], confirm))
        results.append({"timeframe": tf, "swing": K, "touches": touches, "range": rname, "trend": trend, "side": sname,
                        "confirm": confirm, "result": summarise(pd.concat(allt))})
    base = PERIODS[0][0]
    per_year = lambda r: r["result"][base]["trades"] / max(1e-9, sum(min(y, 10.0) for y in years.values()) / len(years)) / len(years)

    def line(x):
        r = x["result"]
        return " | ".join(f"{p[0]}: {r[p[0]]['trades']} trades, " + (f"{r[p[0]]['win']:.0%} right, {r[p[0]]['avg_r']:+.2f} "
                          f"({r[p[0]]['avg_r_before_costs']:+.2f})" if r[p[0]]["trades"] else "—") for p in PERIODS)

    print(f"\n📦 Does staying OUT of a range help? · {', '.join(markets)} · {tf} · target 1:{R:g} · swings of 10 candles, "
          f"any zone, no trend rule, enter on the next candle · avg R after costs (before costs)")
    for sname in ("SELL", "BUY"):
        for rname in RANGES:
            x = next(r for r in results if r["swing"] == 10 and r["touches"] == 1 and r["range"] == rname and not r["trend"]
                     and r["side"] == sname and not r["confirm"])
            print(f"   {sname:<5}{rname:<24}{line(x)}")
    chosen = sorted([x for x in results if x["result"][base]["trades"] >= 100 and x["result"][base]["avg_r"] > 0],
                    key=lambda x: -x["result"][base]["avg_r"])
    print(f"\n🏁 {len(results)} combinations tried · {len(chosen)} made money after costs on {base} with ≥ 100 trades")
    passed = 0
    for x in chosen[:15]:
        r = x["result"]
        ok = all(r[p[0]]["trades"] >= 10 and r[p[0]]["avg_r"] > 0 for p in PERIODS[1:])
        passed += ok
        what = (f"{x['side']} · swings of {x['swing']} · zone touched ≥ {x['touches']}× · {x['range']} · "
                f"{'with the trend' if x['trend'] else 'any trend'} · {'after confirmation' if x['confirm'] else 'next candle'}")
        print(f"   {'✅' if ok else '❌'} {what}\n        {line(x)} · about {per_year(x):.0f} trades a year per market", flush=True)
    if chosen:
        print(f"   → {passed} of the best {min(15, len(chosen))} also made money in BOTH 2025 and 2026")
    else:
        best = sorted([x for x in results if x["result"][base]["trades"] >= 100], key=lambda x: -x["result"][base]["avg_r"])[:5]
        print("   The 5 least bad:")
        for x in best:
            print(f"   {x['side']} · swings {x['swing']} · ≥ {x['touches']}× · {x['range']} · "
                  f"{'trend' if x['trend'] else 'any'} · {'confirm' if x['confirm'] else 'next'}\n        {line(x)}")
    return results


def picture(code: str, tf: str, path: str, bars: int = 260, K: int = 10, rng: tuple = (20, 5.0)) -> None:
    """The last `bars` candles with the zones (orange) and ranges (grey) the code found."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    df = features.candles(store.load_prices(code), tf).iloc[-(bars + MAX_AGE + 2 * K):]
    atr = setups(df, "structure")["atr"].to_numpy()
    res, sup, zones = find_zones(df, atr, K, keep=True)
    _, boxes = find_ranges(df, atr, *rng, keep=True)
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
        if ind[i] and res[i]:
            ax.annotate("▼", (i, h[i]), ha="center", va="bottom", color="#b91c1c", fontsize=11)
        if ind[i] and sup[i]:
            ax.annotate("▲", (i, l[i]), ha="center", va="top", color="#15803d", fontsize=11)
    ax.set_xlim(s - 1, n + 2); ax.set_ylim(l[s:].min() - atr[-1], h[s:].max() + atr[-1])
    step = max(1, bars // 10)
    ax.set_xticks(range(s, n, step)); ax.set_xticklabels([df.index[i].strftime("%d %b %H:%M") for i in range(s, n, step)], fontsize=8)
    ax.set_title(f"{code} · {tf} · orange = support / resistance zones found by the code (darker = touched more often) · "
                 f"grey = sideways range (no trades inside)\n▼ sell signal, ▲ buy signal (indecision candle at a zone, before the range filter)",
                 fontsize=11)
    ax.grid(alpha=0.2)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    print(f"🖼️  saved {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--markets", nargs="+", default=["GOLD"])        # this strategy is for gold
    ap.add_argument("--timeframes", nargs="+", default=["1h", "15m"])
    ap.add_argument("--picture", help="only save a picture of the zones and ranges on the latest candles to this file")
    a = ap.parse_args()
    mk = [m.upper() for m in a.markets if (store.PRICES / f"{m.upper()}_5m.parquet").exists()]
    if not mk:
        raise SystemExit(f"No price history here for {', '.join(a.markets)}. Gold history is on your Mac: run it there.")
    if a.picture:
        picture(mk[0], a.timeframes[0], a.picture)
    else:
        out = []
        for tf in a.timeframes:
            out += run(mk, tf)
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / f"zones_{'-'.join(mk)}.json").write_text(json.dumps(out, indent=1, default=float))
