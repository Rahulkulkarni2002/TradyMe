"""⚡ The "BIG MOVE COMING?" model: will the next 4 candles move MORE than usual?  (not which way)

    python -m research.size_model            (every market whose history is on this computer, all six candle sizes)

Why it exists: the same inputs that cannot tell UP from DOWN (about 50% right) CAN tell a quiet stretch from a wild
one (about 70% right on unseen 2026 data, 75–83% when very sure). So the app shows this honestly on the chart.

  • inputs: the 41 plain ones (market condition + bigger-candle view + candle size + kind of market); no votes
  • answer it learns: "the high-to-low distance of the next 4 candles is above the middle value of the last 500 such
    distances" → about half the time yes, half no
  • one model for every market and candle size; learns up to the end of 2025, scored on 2026 only
  • saved as research/models/SIZE.joblib with its 2026 score per market and candle size (the app shows that score)
"""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from engine.data.base import tf_seconds
from engine.markets import MARKETS
from . import store
from .pooled import MAIN
from .strategy_league import HOLDOUT_START, MODELS, MOOD_COLS, RESULTS, new_model, prepare
from .mtf_features import COLS as MTF_COLS
from .universal import GAP, KINDS, TFS
from .vol_test import H, size_label

PATH = MODELS / "SIZE.joblib"


def inputs(X: pd.DataFrame, tf: str, kind: str) -> pd.DataFrame:
    """The model's inputs from the feature table X (used for learning AND live in the app, so they always match)."""
    M = X[[c for c in MOOD_COLS + MTF_COLS if c in X]].astype("float32").copy()
    M["u_tf_minutes"] = np.float32(tf_seconds(tf) / 60)
    for k in KINDS:
        M[f"u_kind_{k}"] = np.float32(kind == k)
    return M


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--markets", nargs="+")
    ap.add_argument("--rows", type=int, default=60000, help="learning examples per market × candle size")
    a = ap.parse_args()
    codes = [c.upper() for c in (a.markets or MARKETS) if (store.PRICES / f"{c.upper()}_5m.parquet").exists()]
    if not codes:
        raise SystemExit("No price history here. Run  python download_history.py  first.")
    print(f"⚡ BIG-MOVE model for: {', '.join(codes)} · {len(TFS)} candle sizes · next {H} candles", flush=True)
    rng = np.random.default_rng(7)
    trX, trY, tests, cols = [], [], [], None
    for tf in TFS:
        for code in codes:
            df, X, _, _ = prepare(code, tf, *MAIN[tf][:2], mtf=True)
            M = inputs(X, tf, MARKETS[code].kind)
            cols = cols or list(M.columns)
            M = M.reindex(columns=cols)
            y = size_label(df)[0].reindex(M.index)
            known = y.notna().to_numpy()
            ok = np.flatnonzero(known & (M.index < HOLDOUT_START - GAP))
            pick = np.sort(rng.choice(ok, min(a.rows, len(ok)), replace=False))
            trX.append(M.iloc[pick]); trY.append(y.iloc[pick].astype(int).to_numpy())
            m26 = known & (M.index >= HOLDOUT_START)
            if m26.sum() >= 200:
                tests.append((code, tf, M[m26], y[m26].astype(int).to_numpy()))
        print(f"   {tf}: inputs ready", flush=True)
    Xtr, ytr = pd.concat(trX, ignore_index=True), np.concatenate(trY)
    print(f"🏋️  learning from {len(Xtr):,} examples, {len(cols)} inputs…", flush=True)
    model = new_model().fit(Xtr, ytr)
    scores, rows = {}, []
    print(f"\n📊 2026 only · will the next {H} candles move more than usual?")
    print(f"   {'market · candles':<18}{'right':<9}{'when ≥ 70% sure':<22}{'how often that sure':<22}ranking skill")
    for code, tf, Xte, yte in tests:
        p = model.predict_proba(Xte)[:, 1]
        right = (p >= 0.5) == (yte == 1)
        sure = np.abs(p - 0.5) >= 0.20
        big = p >= 0.70
        s = {"right": float(right.mean()), "right_70": float(right[sure].mean()) if sure.sum() >= 30 else None,
             "share_70": float(sure.mean()), "big_right": float((yte[big] == 1).mean()) if big.sum() >= 30 else None,
             "n_big": int(big.sum()), "n": int(len(yte)), "auc": float(roc_auc_score(yte, p))}
        scores[f"{code}_{tf}"] = s
        rows.append({"market": code, "timeframe": tf, **s})
        r70 = f"{s['right_70'] * 100:.1f}%" if s["right_70"] is not None else "—"
        print(f"   {code + ' · ' + tf:<18}{s['right'] * 100:<9.1f}{r70:<22}{s['share_70'] * 100:<22.0f}{s['auc']:.3f}", flush=True)
    print(f"   average: right {np.mean([s['right'] for s in scores.values()]) * 100:.1f}% · "
          f"when ≥ 70% sure {np.mean([s['right_70'] for s in scores.values() if s['right_70']]) * 100:.1f}%")
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "columns": cols, "horizon": H, "markets": codes, "trained_until": str(HOLDOUT_START.date()),
                 "scores": scores}, PATH, compress=3)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "size_model_summary.json").write_text(json.dumps(rows, indent=1, default=float))
    print(f"💾 saved {PATH}  ({PATH.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
