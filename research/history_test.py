"""Does OLD history help or hurt?   python -m research.history_test          (only a test: changes nothing in the app)

The two-input model (support / resistance + candle patterns) for crypto, learning from:
  * everything this computer has,
  * only candles since September 2017,
  * only candles since January 2020.
Two unseen years (2025, 2026). The 2026 exam stops on 9 Nov 2026 on every computer, so two computers can be compared.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from engine.markets import MARKETS
from . import labels, store
from .pooled import MAIN
from .simple_model import GROUPS, simple_inputs
from .strategy_league import HOLDOUT_START, new_model, prepare
from .universal import GAP, T25, targets, with_extra

STOP = pd.Timestamp("2026-11-09", tz="UTC")
EXAMS = {"2025": (T25, HOLDOUT_START), "2026": (HOLDOUT_START, STOP)}
STARTS = {"everything this computer has": None, "only since Sep 2017": "2017-09-01", "only since Jan 2020": "2020-01-01"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["crypto", "gold", "forex"], default="crypto")
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--rows", type=int, default=60000)
    a = ap.parse_args()
    codes = [m for m in MARKETS if MARKETS[m].kind == a.only and (store.PRICES / f"{m}_5m.parquet").exists()]
    tfs, data = GROUPS["long"][0], []
    for tf in tfs:
        for code in codes:
            df, X, V, _ = prepare(code, tf, *MAIN[tf][:2], mtf=True)
            M = simple_inputs(df, V)
            for tag, (Hn, barrier) in targets(tf).items():
                data.append((tf, Hn, barrier, M, labels.triple_barrier(df, Hn, barrier)["label"].reindex(M.index)))
        print(f"   {tf}: inputs ready", flush=True)
    res = {s: {e: [] for e in EXAMS} for s in STARTS}
    for r in range(a.runs):
        for exam, (lo, hi) in EXAMS.items():
            for name, start in STARTS.items():
                rng = np.random.default_rng(300 + 10 * r + (exam == "2026"))
                trX, trY, te = [], [], []
                for tf, Hn, barrier, M, y in data:
                    known = y.notna().to_numpy()
                    ok = known & (M.index < lo - GAP)
                    if start:
                        ok &= M.index >= pd.Timestamp(start, tz=M.index.tz)
                    ok = np.flatnonzero(ok)
                    pick = np.sort(rng.choice(ok, min(a.rows, int(0.7 * len(ok))), replace=False))
                    trX.append(with_extra(M.iloc[pick], tf, a.only, Hn, barrier)); trY.append(y.iloc[pick].astype(int).to_numpy())
                    m = known & (M.index >= lo) & (M.index < hi - GAP)
                    te.append((with_extra(M[m], tf, a.only, Hn, barrier), y[m].astype(int).to_numpy()))
                Xtr = pd.concat(trX, ignore_index=True)
                model = new_model().fit(Xtr, np.concatenate(trY))
                w = n = 0
                for Xte, yte in te:
                    pr = model.predict_proba(Xte[Xtr.columns])[:, 1]
                    sure = np.abs(pr - 0.5) >= 0.05
                    w += int((((pr >= 0.5) == (yte == 1)) & sure).sum()); n += int(sure.sum())
                res[name][exam].append((w / n * 100 if n else 50.0, n, len(Xtr)))
        print(f"   … run {r + 1} of {a.runs} done", flush=True)
    print(f"\n📚 DOES OLD HISTORY HELP? · {a.only.upper()} · {', '.join(codes)} · 1h, 3h · right when ≥ 55% sure · {a.runs} runs · 2026 exam stops 9 Nov")
    print(f"   {'learning from':<32}{'2025':<26}{'2026':<26}{'learning examples':<20}confident calls 2026")
    for name in STARTS:
        cells = ""
        for e in EXAMS:
            g = np.array([x[0] for x in res[name][e]])
            cells += f"{g.mean():.1f}%  ({g.min():.1f} – {g.max():.1f})".ljust(26)
        print(f"   {name:<32}{cells}{int(np.mean([x[2] for x in res[name]['2026']])):<20,}{int(np.mean([x[1] for x in res[name]['2026']])):,}")
