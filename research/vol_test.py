"""Is the model's machinery sound? Same inputs, same model, an EASIER question.

    python -m research.vol_test                              (every market downloaded here · 1h and 15m)
    python -m research.vol_test --markets GOLD --timeframes 1h

Two questions are asked of the SAME model with the SAME inputs, on the SAME candles:
  DIRECTION   will price hit a level above before a level below in the next 4 candles?      (what the app predicts)
  SIZE        will the next 4 candles move MORE than usual?  "More than usual" = the high-to-low distance of the
              next 4 candles is above the middle value of the last 500 such distances (so about half are "yes").

If SIZE scores clearly above 50% and DIRECTION does not, the code and the model work, and direction is simply the
hard part. If both sit at 50%, something in the pipeline is broken.
A simple rule is shown for comparison: "the next 4 candles will be big if the last 4 were big".

Fair test: learn up to the end of 2025, test on 2026 only.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from engine.markets import MARKETS
from . import labels, store
from .league import RESULTS
from .pooled import MAIN
from .strategy_league import HOLDOUT_START, agreement, model_inputs, new_model, prepare
from .universal import GAP

H = 4


def size_label(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """(label, simple-rule guess). Range of the NEXT H candles vs the median of the last 500 completed ranges."""
    hi = df["high"].rolling(H).max().shift(-H)                # the next H candles (not this one)
    lo = df["low"].rolling(H).min().shift(-H)
    nxt = (hi - lo) / df["close"]
    past = (df["high"].rolling(H).max() - df["low"].rolling(H).min()) / df["close"]      # the last H candles, known now
    usual = past.rolling(500, min_periods=200).median()
    y = (nxt > usual).astype(float).where(nxt.notna() & usual.notna())
    return y, (past > usual).astype(float)


def run(codes: list[str], tf: str, rows: int) -> dict:
    rng = np.random.default_rng(7)
    tr = {"direction": [[], []], "size": [[], []]}
    te = {"direction": [[], []], "size": [[], [], []]}
    for code in codes:
        df, X, V, _ = prepare(code, tf, *MAIN[tf][:2], mtf=True)
        M = model_inputs(V, agreement(V), X).astype("float32")
        ys, naive = size_label(df)
        targets = {"direction": labels.triple_barrier(df, H, 0.7)["label"].reindex(M.index), "size": ys.reindex(M.index)}
        for name, y in targets.items():
            known = y.notna().to_numpy()
            ok = np.flatnonzero(known & (M.index < HOLDOUT_START - GAP))
            pick = np.sort(rng.choice(ok, min(rows, len(ok)), replace=False))
            tr[name][0].append(M.iloc[pick]); tr[name][1].append(y.iloc[pick].astype(int).to_numpy())
            m26 = known & (M.index >= HOLDOUT_START)
            te[name][0].append(M[m26]); te[name][1].append(y[m26].astype(int).to_numpy())
            if name == "size":
                te[name][2].append(naive.reindex(M.index)[m26].to_numpy())
        print(f"   {code} {tf}: inputs ready", flush=True)
    out = {"timeframe": tf, "markets": codes}
    print(f"\n📊 {', '.join(codes)} · {tf} · next {H} candles · learned up to 2025, tested on 2026 · same {tr['size'][0][0].shape[1]} inputs")
    print(f"   {'question':<44}{'right':<10}{'ranking skill':<16}{'right when ≥ 60% sure':<26}{'right when ≥ 70% sure'}")
    for name, label in (("direction", "DIRECTION: up or down?"), ("size", "SIZE: bigger move than usual?")):
        Xtr, ytr = pd.concat(tr[name][0], ignore_index=True), np.concatenate(tr[name][1])
        Xte, yte = pd.concat(te[name][0], ignore_index=True), np.concatenate(te[name][1])
        p = new_model().fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        right = (p >= 0.5) == (yte == 1)
        cell = lambda edge: (f"{right[np.abs(p - .5) >= edge].mean() * 100:.1f}% of {int((np.abs(p - .5) >= edge).sum()):,}"
                             if (np.abs(p - .5) >= edge).sum() >= 30 else "—")
        out[name] = {"right": float(right.mean()), "auc": float(roc_auc_score(yte, p)), "n": int(len(yte)), "yes_share": float(yte.mean())}
        print(f"   {label:<44}{right.mean() * 100:<10.1f}{out[name]['auc']:<16.3f}{cell(0.10):<26}{cell(0.20)}", flush=True)
        if name == "size":
            nv = np.concatenate(te[name][2])
            out["size_simple_rule"] = float((nv == yte).mean())
            print(f"   {'  simple rule: big if the last 4 were big':<44}{(nv == yte).mean() * 100:<10.1f}")
            print(f"   ('yes' happened {yte.mean() * 100:.0f}% of the time in 2026, so always guessing one side scores {max(yte.mean(), 1 - yte.mean()) * 100:.0f}%)")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--markets", nargs="+")
    ap.add_argument("--timeframes", nargs="+", default=["1h", "15m"])
    ap.add_argument("--rows", type=int, default=60000, help="learning examples per market")
    a = ap.parse_args()
    mk = [m.upper() for m in (a.markets or MARKETS) if (store.PRICES / f"{m.upper()}_5m.parquet").exists()]
    if not mk:
        raise SystemExit("No price history here. Run  python download_history.py  first.")
    res = [run(mk, tf, a.rows) for tf in a.timeframes]
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"vol_test_{'-'.join(mk)}.json").write_text(json.dumps(res, indent=1, default=float))
