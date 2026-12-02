"""🎯 Can NEW information make the model better at UP or DOWN? Each new block is added and measured.

    python -m research.improve                               (BTC ETH SOL XRP · all six candle sizes)
    python -m research.improve --timeframes 1h 15m

Needs (once):   python download_history.py --only crypto
                python -m research.flow --download
                python -m research.sources.binance_futures BTC ETH SOL XRP

The base is the 41 plain inputs (market condition, bigger-candle view, "the question"); the 82 vote inputs are left
out because the vote search showed they add nothing. Then one block of NEW information is added at a time:

  FLOW      buy vs sell pressure inside each candle, number and size of trades            (research/flow.py)
  FUTURES   funding rate, open interest, long / short crowd, taker flow on futures        (research/futures_features.py)
  LEAD      what Bitcoin just did, and whether this coin is stronger or weaker than it    (research/btc_lead.py)
  ALL       the three together

Each version is scored TWICE, on two different unseen years, so a lucky year cannot fool us:
  exam 1   learn up to 2024 → test on 2025
  exam 2   learn up to 2025 → test on 2026
A block only counts as a real improvement if it beats the base in BOTH exams by more than the luck band.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from engine.strategies.library import INFO
from . import btc_lead, flow, labels, store
from .futures_features import FUT_COLS
from .league import RESULTS
from .pooled import MAIN
from .strategy_league import HOLDOUT_START, agreement, model_inputs, new_model, prepare
from .universal import GAP, T25, targets, with_extra

SUMMARY = ("n_buy", "n_sell", "n_active", "agree")
BLOCKS = {"BASE": [], "FLOW": ["fl_"], "FUTURES": ["fut_"], "LEAD": ["btc_", "rel_"], "ALL": ["fl_", "fut_", "btc_", "rel_"]}


def inputs(code: str, tf: str):
    df, X, V, _ = prepare(code, tf, *MAIN[tf][:2], futures=True, mtf=True)
    full = model_inputs(V, agreement(V), X).astype("float32")
    drop = [c for c in full.columns if c in INFO or c in SUMMARY or c.startswith("fam_")]
    M = full.drop(columns=drop).rename(columns={c: f"fut_{c}" for c in FUT_COLS})
    M = pd.concat([M, flow.build(code, df, tf).reindex(M.index)], axis=1)
    lead = btc_lead.build(df, tf).reindex(M.index) if code != "BTC" else pd.DataFrame(np.nan, index=M.index, columns=btc_lead.COLS)
    M = pd.concat([M, lead.astype("float32")], axis=1)
    for c in btc_lead.COINS:
        M[f"coin_{c}"] = np.float32(code == c)
    return df, M


def run(codes: list[str], tf: str, rows: int) -> dict:
    rng = np.random.default_rng(7)
    sets = {k: ([], []) for k in ("tr24", "te25", "tr25", "te26")}
    for code in codes:
        df, M = inputs(code, tf)
        idx = M.index
        for tag, (Hn, barrier) in targets(tf).items():
            y = labels.triple_barrier(df, Hn, barrier)["label"].reindex(idx)
            known = y.notna().to_numpy()
            pick = lambda m: np.sort(rng.choice(np.flatnonzero(m), min(rows, int(m.sum())), replace=False))
            masks = {"tr24": pick(known & (idx < T25 - GAP)), "te25": np.flatnonzero(known & (idx >= T25) & (idx < HOLDOUT_START - GAP)),
                     "tr25": pick(known & (idx < HOLDOUT_START - GAP)), "te26": np.flatnonzero(known & (idx >= HOLDOUT_START))}
            for k, r in masks.items():
                sets[k][0].append(with_extra(M.iloc[r], tf, "crypto", Hn, barrier))
                sets[k][1].append(y.iloc[r].astype(int).to_numpy())
        print(f"   {code} {tf}: inputs ready", flush=True)
    D = {k: (pd.concat(v[0], ignore_index=True), np.concatenate(v[1])) for k, v in sets.items()}
    all_cols = list(D["tr24"][0].columns)
    new = [c for c in all_cols if c.startswith(("fl_", "fut_", "btc_", "rel_"))]
    base = [c for c in all_cols if c not in new]
    out = {"timeframe": tf, "markets": codes, "versions": {}}
    luck = {y: 1.0 / np.sqrt(len(D[k][1])) for y, k in (("2025", "te25"), ("2026", "te26"))}
    print(f"\n📊 {', '.join(codes)} · {tf} · UP or DOWN · luck band (ranking skill): 2025 ±{luck['2025']:.4f} · 2026 ±{luck['2026']:.4f}")
    print(f"   {'inputs':<22}{'count':<7}{'2025: skill · right · right ≥55% sure':<46}{'2026: skill · right · right ≥55% sure':<46}verdict")
    ref = {}
    for name, prefixes in BLOCKS.items():
        cols = base + [c for c in new if c.startswith(tuple(prefixes))] if prefixes else base
        row, cells = {"inputs": len(cols)}, ""
        for year, tr, te in (("2025", "tr24", "te25"), ("2026", "tr25", "te26")):
            p = new_model().fit(D[tr][0][cols], D[tr][1]).predict_proba(D[te][0][cols])[:, 1]
            y = D[te][1]
            right = (p >= 0.5) == (y == 1)
            sure = np.abs(p - 0.5) >= 0.05
            row[year] = {"auc": float(roc_auc_score(y, p)), "right": float(right.mean()),
                         "right_55": float(right[sure].mean()) if sure.sum() >= 30 else None, "n_55": int(sure.sum())}
            r = row[year]
            cells += (f"{r['auc']:.4f} · {r['right'] * 100:.2f}% · " + (f"{r['right_55'] * 100:.1f}% of {r['n_55']:,}" if r["right_55"] else "—")).ljust(46)
        if name == "BASE":
            ref, verdict = row, "(the reference)"
        else:
            d25, d26 = row["2025"]["auc"] - ref["2025"]["auc"], row["2026"]["auc"] - ref["2026"]["auc"]
            verdict = ("✅ better in BOTH years" if d25 > luck["2025"] and d26 > luck["2026"]
                       else "🟡 better in one year only" if d25 > luck["2025"] or d26 > luck["2026"] else "❌ no real change")
            verdict += f" ({d25:+.4f}, {d26:+.4f})"
        out["versions"][name] = row
        print(f"   {name:<22}{len(cols):<7}{cells}{verdict}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--markets", nargs="+", default=["BTC", "ETH", "SOL", "XRP"])
    ap.add_argument("--timeframes", nargs="+", default=["1h", "3h", "30m", "15m", "10m", "5m"])
    ap.add_argument("--rows", type=int, default=30000, help="learning examples per market × look-ahead")
    a = ap.parse_args()
    mk = [m.upper() for m in a.markets if (store.PRICES / f"{m.upper()}_5m.parquet").exists() and (flow.FLOW / f"{m.upper()}_5m.parquet").exists()]
    if not mk:
        raise SystemExit("Missing history. See the three download commands at the top of this file.")
    res = []
    for tf in a.timeframes:
        res.append(run(mk, tf, a.rows))
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / f"improve_{'-'.join(mk)}.json").write_text(json.dumps(res, indent=1, default=float))
