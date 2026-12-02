"""Which strategy votes does the model really need? Many combinations are tried, chosen fairly.

    python -m research.vote_search                           (every market downloaded here · 1 hour)
    python -m research.vote_search --timeframes 15m --markets BTC ETH

What is tried (the other 52 inputs — market condition, bigger-candle view, "the question" — are always kept):
  1. all 71 votes · no votes at all
  2. take ONE family away at a time (7 tries) · keep ONLY one family (7 tries)
  3. no votes + ONE single vote (71 tries): does any single vote add something on its own?
  4. combinations built from step 3: the best single vote of each family ("one from trend, one from bounce, …"),
     the 10 best single votes, and Rahul's idea (candle patterns + chart patterns + session only)

Fair choosing — this matters, because with ~90 tries some will look good by luck:
  • every try learns from data up to the end of 2024 and is ranked on 2025
  • only the winners of that ranking are then trained up to the end of 2025 and tested ONCE on 2026
  • the 2026 numbers are never used to choose anything
"Ranking skill" (AUC): 0.500 = coin flip. A difference smaller than the "luck band" printed below means nothing.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from engine.markets import MARKETS
from engine.strategies.library import INFO
from . import labels, store
from .league import RESULTS
from .pooled import MAIN
from .strategy_league import HOLDOUT_START, agreement, model_inputs, new_model, prepare
from .universal import GAP, T25, targets, with_extra

SUMMARY = ("n_buy", "n_sell", "n_active", "agree")
FAMILY = {k: v[1] for k, v in INFO.items()}
NICE = {"trend": "trend", "reversion": "bounce", "breakout": "breakout", "momentum": "momentum", "pattern": "candle patterns",
        "chart": "chart patterns", "session": "session"}


class Data:
    def __init__(self, codes: list[str], tf: str, rows: int):
        rng = np.random.default_rng(7)
        self.tf, self.items = tf, []
        for code in codes:
            df, X, V, _ = prepare(code, tf, *MAIN[tf][:2], mtf=True)
            full = model_inputs(V, agreement(V), X).astype("float32")
            votes = [c for c in full.columns if c in INFO]
            base = full.drop(columns=votes + [c for c in full.columns if c in SUMMARY or c.startswith("fam_")])
            self.votes = votes
            idx = full.index
            for tag, (Hn, barrier) in targets(tf).items():
                y = labels.triple_barrier(df, Hn, barrier)["label"].reindex(idx)
                known = y.notna().to_numpy()
                pick = lambda m: np.sort(rng.choice(np.flatnonzero(m), min(rows, int(m.sum())), replace=False))
                self.items.append({"code": code, "tag": tag, "H": Hn, "barrier": barrier, "kind": MARKETS[code].kind,
                                   "V": V[votes], "base": base, "y": y,
                                   "tr24": pick(known & (idx < T25 - GAP)),
                                   "va25": np.flatnonzero(known & (idx >= T25) & (idx < HOLDOUT_START - GAP)),
                                   "tr25": pick(known & (idx < HOLDOUT_START - GAP)),
                                   "te26": np.flatnonzero(known & (idx >= HOLDOUT_START))})
            print(f"   {code} {tf}: inputs ready", flush=True)
        self._cache: dict = {}

    def matrix(self, subset: tuple[str, ...], it: dict) -> pd.DataFrame:
        key = (subset, it["code"])
        if key not in self._cache:
            if len(self._cache) > 8:
                self._cache.clear()
            parts = [it["base"]]
            if subset:
                Vs = it["V"][list(subset)]
                A = agreement(Vs)
                fams = {FAMILY[c] for c in subset}
                A = A[[c for c in A.columns if not c.startswith("fam_") or c[4:] in fams]]
                parts = [Vs.astype("float32"), A.astype("float32"), it["base"]]
            self._cache[key] = pd.concat(parts, axis=1)
        return self._cache[key]

    def xy(self, subset: tuple[str, ...], which: str):
        Xs, ys = [], []
        for it in self.items:
            rows = it[which]
            if len(rows) == 0:
                continue
            Xs.append(with_extra(self.matrix(subset, it).iloc[rows], self.tf, it["kind"], it["H"], it["barrier"]))
            ys.append(it["y"].iloc[rows].astype(int).to_numpy())
        return pd.concat(Xs, ignore_index=True), np.concatenate(ys)

    def score(self, subset: tuple[str, ...], train: str, test: str) -> dict:
        Xtr, ytr = self.xy(subset, train)
        Xte, yte = self.xy(subset, test)
        p = new_model().fit(Xtr, ytr).predict_proba(Xte[Xtr.columns])[:, 1]
        right = (p >= 0.5) == (yte == 1)
        sure = np.abs(p - 0.5) >= 0.05
        return {"inputs": Xtr.shape[1], "n": int(len(yte)), "auc": float(roc_auc_score(yte, p)), "right": float(right.mean()),
                "right_55": float(right[sure].mean()) if sure.sum() >= 30 else None, "n_55": int(sure.sum())}


def run(codes: list[str], tf: str, rows: int) -> dict:
    D = Data(codes, tf, rows)
    votes = D.votes
    fam_votes = {f: tuple(v for v in votes if FAMILY[v] == f) for f in NICE}
    tries: dict[str, tuple[str, ...]] = {"ALL 71 votes (today's model)": tuple(votes), "NO votes": ()}
    for f, vs in fam_votes.items():
        tries[f"all votes EXCEPT {NICE[f]} ({len(vs)})"] = tuple(v for v in votes if v not in vs)
        tries[f"ONLY the {NICE[f]} votes ({len(vs)})"] = vs
    tries["Rahul's idea: candle + chart patterns + session"] = fam_votes["pattern"] + fam_votes["chart"] + fam_votes["session"]
    single = {v: (v,) for v in votes}
    t0, sel = time.time(), {}
    total = len(tries) + len(single) + 2
    for i, (name, sub) in enumerate({**tries, **{f"no votes + {v}": s for v, s in single.items()}}.items(), 1):
        sel[name] = {"subset": list(sub), **D.score(sub, "tr24", "va25")}
        if i % 10 == 0:
            print(f"   … {i} of {total} tries done ({(time.time() - t0) / 60:.0f} min)", flush=True)
    base_auc = sel["NO votes"]["auc"]
    best_of = {f: max(vs, key=lambda v: sel[f"no votes + {v}"]["auc"]) for f, vs in fam_votes.items()}
    ranked_single = sorted(votes, key=lambda v: -sel[f"no votes + {v}"]["auc"])
    combos = {"ONE from each family: " + ", ".join(INFO[v][0] for v in best_of.values()): tuple(best_of.values()),
              "the 10 best single votes": tuple(ranked_single[:10])}
    for name, sub in combos.items():
        sel[name] = {"subset": list(sub), **D.score(sub, "tr24", "va25")}
    n_val = sel["NO votes"]["n"]
    luck = 0.5 / np.sqrt(n_val) * 2          # ≈ 2 standard errors of an AUC near 0.5 on this many candles
    print(f"\n🔎 {', '.join(codes)} · {tf} · learned up to 2024, ranked on 2025 ({n_val:,} predictions)")
    print(f"   luck band: differences in ranking skill smaller than about {luck:.4f} mean nothing\n")
    show = [n for n in sel if not n.startswith("no votes + ")]
    print(f"   {'what the model was given':<64}{'inputs':<8}{'ranking skill':<15}{'right, all':<12}right when ≥ 55% sure")
    for name in sorted(show, key=lambda n: -sel[name]["auc"]):
        r = sel[name]
        s55 = f"{r['right_55'] * 100:.1f}% of {r['n_55']:,}" if r["right_55"] is not None else "—"
        print(f"   {name[:62]:<64}{r['inputs']:<8}{r['auc']:<15.4f}{r['right'] * 100:<12.2f}{s55}")
    helped = [(v, sel[f"no votes + {v}"]["auc"] - base_auc) for v in ranked_single]
    print(f"\n   Single votes added to 'no votes' (ranking skill {base_auc:.4f}): "
          f"{sum(d > luck for _, d in helped)} of {len(helped)} helped by more than the luck band, "
          f"{sum(d < -luck for _, d in helped)} hurt by more than it")
    print("   best 10:  " + " · ".join(f"{INFO[v][0]} ({NICE[FAMILY[v]]}) {d:+.4f}" for v, d in helped[:10]))
    print("   worst 5:  " + " · ".join(f"{INFO[v][0]} ({NICE[FAMILY[v]]}) {d:+.4f}" for v, d in helped[-5:]))
    # ── the final exam: the winners of 2025, plus the reference points, tested once on 2026 ──
    winners = sorted(show, key=lambda n: -sel[n]["auc"])[:3]
    finalists = list(dict.fromkeys(["ALL 71 votes (today's model)", "NO votes", "Rahul's idea: candle + chart patterns + session"] + winners))
    print(f"\n🏁 Final exam on 2026 (learned up to 2025) · the 3 best of 2025 are marked ★")
    print(f"   {'what the model was given':<64}{'inputs':<8}{'ranking skill':<15}{'right, all':<12}right when ≥ 55% sure")
    final = {}
    for name in finalists:
        r = final[name] = D.score(tuple(sel[name]["subset"]), "tr25", "te26")
        s55 = f"{r['right_55'] * 100:.1f}% of {r['n_55']:,}" if r["right_55"] is not None else "—"
        print(f"   {('★ ' if name in winners else '  ') + name[:60]:<64}{r['inputs']:<8}{r['auc']:<15.4f}{r['right'] * 100:<12.2f}{s55}", flush=True)
    print(f"   luck band on 2026: about {0.5 / np.sqrt(final['NO votes']['n']) * 2:.4f}")
    return {"timeframe": tf, "markets": codes, "selection_2025": sel, "final_2026": final, "winners": winners}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--markets", nargs="+")
    ap.add_argument("--timeframes", nargs="+", default=["1h"])
    ap.add_argument("--rows", type=int, default=12000, help="learning examples per market × look-ahead")
    a = ap.parse_args()
    mk = [m.upper() for m in (a.markets or MARKETS) if (store.PRICES / f"{m.upper()}_5m.parquet").exists()]
    if not mk:
        raise SystemExit("No price history here. Run  python download_history.py  first.")
    out = [run(mk, tf, a.rows) for tf in a.timeframes]
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"vote_search_{'-'.join(mk)}.json").write_text(json.dumps(out, indent=1, default=float))
