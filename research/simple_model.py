"""A SIMPLE model, as Rahul asked: very few inputs. Only (1) support and resistance, (2) the famous candle patterns.

    python -m research.simple_model                               (every market downloaded here · 1h and 15m)
    python -m research.simple_model --timeframes 5m 10m 15m 30m 1h 3h
    python -m research.simple_model --markets GOLD --timeframes 1h          (on your Mac)

1. SUPPORT AND RESISTANCE (9 inputs). The zones are the ones the code already draws on the chart: a thin band on every
   big swing high and low, merged when they overlap, valid from both sides (a broken support becomes resistance).
     sr_up, sr_down            how far the nearest zone ABOVE / BELOW the price is (in normal candles)
     sr_str_up, sr_str_down    how many times price turned at that zone
     sr_inside                 the price is inside a zone now (and how strong that zone is)
     sr_at_res, sr_at_sup      this candle came UP to a zone / DOWN to a zone (and how strong it is)
     sr_room                   room above minus room below (positive = more room to rise)
     sr_range                  the price is inside a tight sideways range

2. CANDLE PATTERNS (18 inputs). Each famous pattern says what it MEANS: +1 = bullish, −1 = bearish, 0 = not there.
     hammer · hanging man · inverted hammer · shooting star · dragonfly / gravestone doji · marubozu · engulfing ·
     harami · piercing line / dark cloud · tweezer · kicker · morning / evening star · three soldiers / crows ·
     three inside · three outside · three methods, plus "indecision candle" and the sum of all of them

3. PATTERN AT A LEVEL (4 inputs, tried as an extra version): a bullish pattern at support, a bearish pattern at
   resistance, an indecision candle at support, an indecision candle at resistance.

Versions compared (same candles, same model type, same learning examples):
  S/R only · patterns only · S/R + patterns · S/R + patterns + "pattern at a level" · today's 41 plain inputs

Scored on TWO unseen years: learn up to 2024 → test 2025, and learn up to 2025 → test 2026.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from engine.markets import MARKETS
from engine.strategies.library import INFO
from . import labels, store
from .league import RESULTS
from .pooled import MAIN
from .size_model import inputs as plain_inputs
from .strategy_league import HOLDOUT_START, new_model, prepare
from .universal import GAP, T25, targets, with_extra
from .user_strategies import setups
from .zones import find_ranges, find_zones

PATTERNS = [k for k, v in INFO.items() if v[1] == "pattern" and k.startswith("cdl_")]


def sr_inputs(df: pd.DataFrame, K: int = 20) -> pd.DataFrame:
    atr = setups(df, "structure")["atr"].to_numpy()
    f: dict = {}
    res, sup, _ = find_zones(df, atr, K, feat=f)
    inside_range, _ = find_ranges(df, atr, 20, 4.0)
    return pd.DataFrame({"sr_up": f["up"], "sr_down": f["down"], "sr_str_up": f["str_up"], "sr_str_down": f["str_down"],
                         "sr_inside": f["inside"], "sr_at_res": res, "sr_at_sup": sup, "sr_room": f["up"] - f["down"],
                         "sr_range": inside_range.astype(float)}, index=df.index).astype("float32")


def pattern_inputs(df: pd.DataFrame, V: pd.DataFrame) -> pd.DataFrame:
    P = V[[c for c in PATTERNS if c in V]].astype("float32").copy()
    o, h, l, c = (df[k] for k in ("open", "high", "low", "close"))
    rng = (h - l).replace(0, np.nan)
    P["cdl_indecision"] = ((c - o).abs() <= 0.3 * rng).astype("float32").reindex(P.index)
    P["cdl_sum"] = P[[c_ for c_ in PATTERNS if c_ in P]].sum(axis=1)
    return P


def build(code: str, tf: str):
    df, X, V, _ = prepare(code, tf, *MAIN[tf][:2], mtf=True)
    S = sr_inputs(df).reindex(V.index)
    P = pattern_inputs(df, V)
    C = pd.DataFrame({"at_bull_sup": (P["cdl_sum"] > 0) * (S["sr_at_sup"] > 0), "at_bear_res": (P["cdl_sum"] < 0) * (S["sr_at_res"] > 0),
                      "at_ind_sup": P["cdl_indecision"] * (S["sr_at_sup"] > 0), "at_ind_res": P["cdl_indecision"] * (S["sr_at_res"] > 0)},
                     index=V.index).astype("float32")
    B = plain_inputs(X, tf, MARKETS[code].kind).drop(columns=[c for c in ("u_tf_minutes",) if c in X]).add_prefix("b_")
    return df, pd.concat([S, P, C, B], axis=1)


def run(codes: list[str], tf: str, rows: int) -> dict:
    rng = np.random.default_rng(7)
    sets = {k: ([], []) for k in ("tr24", "te25", "tr25", "te26")}
    for code in codes:
        df, M = build(code, tf)
        idx = M.index
        for tag, (Hn, barrier) in targets(tf).items():
            y = labels.triple_barrier(df, Hn, barrier)["label"].reindex(idx)
            known = y.notna().to_numpy()
            pick = lambda m: np.sort(rng.choice(np.flatnonzero(m), min(rows, int(m.sum())), replace=False))
            masks = {"tr24": pick(known & (idx < T25 - GAP)), "te25": np.flatnonzero(known & (idx >= T25) & (idx < HOLDOUT_START - GAP)),
                     "tr25": pick(known & (idx < HOLDOUT_START - GAP)), "te26": np.flatnonzero(known & (idx >= HOLDOUT_START))}
            for k, r in masks.items():
                sets[k][0].append(with_extra(M.iloc[r], tf, MARKETS[code].kind, Hn, barrier))
                sets[k][1].append(y.iloc[r].astype(int).to_numpy())
        print(f"   {code} {tf}: inputs ready", flush=True)
    D = {k: (pd.concat(v[0], ignore_index=True), np.concatenate(v[1])) for k, v in sets.items()}
    cols = list(D["tr24"][0].columns)
    q = [c for c in cols if c.startswith("u_")]                        # candle size, look-ahead, kind of market
    sr = [c for c in cols if c.startswith("sr_")]
    pat = [c for c in cols if c.startswith("cdl_")]
    combo = [c for c in cols if c.startswith("at_")]
    versions = {"S/R only": sr, "candle patterns only": pat, "S/R + candle patterns": sr + pat,
                "S/R + patterns + pattern-at-a-level": sr + pat + combo, "today's plain inputs (reference)": [c for c in cols if c.startswith("b_")]}
    luck = {y: 1.0 / np.sqrt(len(D[k][1])) for y, k in (("2025", "te25"), ("2026", "te26"))}
    out = {"timeframe": tf, "markets": codes, "versions": {}}
    print(f"\n📊 {', '.join(codes)} · {tf} · UP or DOWN · luck band (ranking skill): 2025 ±{luck['2025']:.4f} · 2026 ±{luck['2026']:.4f}"
          f"   (0.5000 = coin flip)")
    print(f"   {'inputs':<40}{'count':<7}{'2025: skill · right · right ≥55% sure':<46}{'2026: skill · right · right ≥55% sure'}")
    best = None
    for name, vc in versions.items():
        use = vc + q
        row, cells = {"inputs": len(vc)}, ""
        for year, tr, te in (("2025", "tr24", "te25"), ("2026", "tr25", "te26")):
            mdl = new_model().fit(D[tr][0][use], D[tr][1])
            p = mdl.predict_proba(D[te][0][use])[:, 1]
            y = D[te][1]
            right = (p >= 0.5) == (y == 1)
            sure = np.abs(p - 0.5) >= 0.05
            row[year] = {"auc": float(roc_auc_score(y, p)), "right": float(right.mean()),
                         "right_55": float(right[sure].mean()) if sure.sum() >= 30 else None, "n_55": int(sure.sum())}
            r = row[year]
            cells += (f"{r['auc']:.4f} · {r['right'] * 100:.2f}% · " + (f"{r['right_55'] * 100:.1f}% of {r['n_55']:,}" if r["right_55"] else "never that sure")).ljust(46)
            if name == "S/R + patterns + pattern-at-a-level" and year == "2026":
                best = (mdl, use)
        out["versions"][name] = row
        print(f"   {name:<40}{len(vc):<7}{cells}", flush=True)
    if best:                                                  # which of the few inputs the model leaned on (2026)
        from sklearn.inspection import permutation_importance
        Xte, yte = D["te26"]
        take = np.random.default_rng(1).choice(len(yte), min(30000, len(yte)), replace=False)
        pi = permutation_importance(best[0], Xte[best[1]].iloc[take], yte[take], n_repeats=3, random_state=1, scoring="roc_auc")
        top = pd.Series(pi.importances_mean, index=best[1]).sort_values(ascending=False)
        top = top[[c for c in top.index if not c.startswith("u_")]]
        print("   most useful of these inputs (2026): " + " · ".join(f"{k} {v:+.4f}" for k, v in top.head(8).items()))
        out["importance"] = top.to_dict()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--markets", nargs="+")
    ap.add_argument("--timeframes", nargs="+", default=["1h", "15m"])
    ap.add_argument("--rows", type=int, default=30000, help="learning examples per market × look-ahead")
    a = ap.parse_args()
    mk = [m.upper() for m in (a.markets or MARKETS) if (store.PRICES / f"{m.upper()}_5m.parquet").exists()]
    if not mk:
        raise SystemExit("No price history here. Run  python download_history.py  first.")
    res = []
    for tf in a.timeframes:
        res.append(run(mk, tf, a.rows))
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / f"simple_model_{'-'.join(mk)}.json").write_text(json.dumps(res, indent=1, default=float))
