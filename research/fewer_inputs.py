"""Does the model need all 71 strategy votes? Same model, fewer inputs, scored on 2026 only.

    python -m research.fewer_inputs                                  (every market downloaded here · 1h and 15m)
    python -m research.fewer_inputs --markets GOLD EURUSD --timeframes 1h

Versions (everything else identical: same candles, same learning examples, same model settings):
  A  all 123 inputs (today's model)
  B  WITHOUT the trend, bounce, breakout and momentum votes (40 of them) → keeps candle patterns, chart patterns
     and session votes; the vote summary is re-counted from the votes that are kept
  C  WITHOUT any votes or vote summary → only market condition, bigger-candle view and "the question"
  D  ONLY the votes and their summary → no market condition, no bigger-candle view

Note: without the trend / momentum VOTES the model still sees trend and momentum as plain numbers (distance from
the 200 average, slope of the 50 average, RSI and MACD on bigger candles). The votes are those ideas as yes/no rules.

Fair test: learn up to the end of 2025, test on 2026 only.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from engine.markets import MARKETS
from engine.strategies.library import INFO
from . import labels, store
from .league import RESULTS
from .pooled import MAIN
from .sr_features import score
from .strategy_league import HOLDOUT_START, agreement, model_inputs, new_model, prepare
from .universal import GAP, targets, with_extra

DROP_FAMILIES = ("trend", "reversion", "breakout", "momentum")
SUMMARY = ("n_buy", "n_sell", "n_active", "agree")


def run(codes: list[str], tf: str, rows: int) -> list[dict]:
    rng = np.random.default_rng(7)
    tr = {k: [] for k in "ABCD"}
    trY, test = [], []
    for code in codes:
        kind = MARKETS[code].kind
        df, X, V, _ = prepare(code, tf, *MAIN[tf][:2], mtf=True)
        keep_votes = [c for c in V.columns if INFO.get(c, ("", ""))[1] not in DROP_FAMILIES]
        full = model_inputs(V, agreement(V), X).astype("float32")
        fewer = model_inputs(V[keep_votes], agreement(V[keep_votes]), X).astype("float32")
        votes = [c for c in full.columns if c in INFO]
        summ = [c for c in full.columns if c in SUMMARY or c.startswith("fam_")]
        sets = {"A": full, "B": fewer, "C": full.drop(columns=votes + summ), "D": full[votes + summ]}
        for tag, (Hn, barrier) in targets(tf).items():
            y = labels.triple_barrier(df, Hn, barrier)["label"].reindex(full.index)
            known = y.notna().to_numpy()
            ok = np.flatnonzero(known & (full.index < HOLDOUT_START - GAP))
            pick = np.sort(rng.choice(ok, min(rows, len(ok)), replace=False))
            m26 = known & (full.index >= HOLDOUT_START)
            for k, M in sets.items():
                tr[k].append(with_extra(M.iloc[pick], tf, kind, Hn, barrier))
            trY.append(y.iloc[pick].astype(int).to_numpy())
            if m26.sum() >= 100:
                test.append((f"{code}_{tf}{tag}", {k: with_extra(M[m26], tf, kind, Hn, barrier) for k, M in sets.items()},
                             y[m26].astype(int).to_numpy()))
        print(f"   {code} {tf}: inputs ready", flush=True)
    ytr = np.concatenate(trY)
    fits, n_in = {}, {}
    for k in "ABCD":
        Xtr = pd.concat(tr[k], ignore_index=True)
        n_in[k] = Xtr.shape[1]
        fits[k] = (new_model().fit(Xtr, ytr), list(Xtr.columns))
        print(f"   {tf}: version {k} learned from {len(Xtr):,} examples with {n_in[k]} inputs", flush=True)
    out = []
    for name, Xs, yte in test:
        row = {"model": name, "timeframe": tf}
        for k, (mdl, cols) in fits.items():
            row[k] = score(mdl.predict_proba(Xs[k][cols])[:, 1], yte)
        out.append(row)
    names = {"A": "all inputs (today)", "B": "no trend / bounce / breakout / momentum votes", "C": "no votes at all",
             "D": "only the votes"}
    print(f"\n📊 {', '.join(codes)} · {tf} · 2026 only")
    print(f"   {'version':<50}{'inputs':<8}{'right, all':<12}{'ranking skill':<15}{'right when ≥ 55% sure':<26}{'right when ≥ 60% sure'}")
    for k in "ABCD":
        n55 = sum(r[k]["n_55"] for r in out if r[k]["right_55"] is not None)
        w55 = sum(r[k]["right_55"] * r[k]["n_55"] for r in out if r[k]["right_55"] is not None)
        n60 = sum(r[k]["n_60"] for r in out if r[k]["right_60"] is not None)
        w60 = sum(r[k]["right_60"] * r[k]["n_60"] for r in out if r[k]["right_60"] is not None)
        a55 = f"{w55 / max(n55, 1) * 100:.1f}% of {n55:,}"
        a60 = f"{w60 / max(n60, 1) * 100:.1f}% of {n60:,}"
        print(f"   {k + '  ' + names[k]:<50}{n_in[k]:<8}{np.mean([r[k]['right_all'] for r in out]) * 100:<12.2f}"
              f"{np.mean([r[k]['auc'] for r in out]):<15.4f}{a55:<26}{a60}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--markets", nargs="+")
    ap.add_argument("--timeframes", nargs="+", default=["1h", "15m"])
    ap.add_argument("--rows", type=int, default=40000, help="learning examples per market × look-ahead")
    a = ap.parse_args()
    mk = [m.upper() for m in (a.markets or MARKETS) if (store.PRICES / f"{m.upper()}_5m.parquet").exists()]
    if not mk:
        raise SystemExit("No price history here. Run  python download_history.py  first.")
    res = []
    for tf in a.timeframes:
        res += run(mk, tf, a.rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"fewer_inputs_{'-'.join(mk)}.json").write_text(json.dumps(res, indent=1, default=float))
