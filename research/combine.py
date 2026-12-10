"""FIND THE BEST COMBINATION of inputs, step by step.   (only a test: changes nothing in the app)

    python -m research.combine                       ALL markets, gold first, then forex, then crypto: combine the inputs
                                                     that improved in run 1 (crypto learns from Sep 2017 on)
    python -m research.combine --only gold           one kind of market only
    python -m research.combine --no-pairs            skip trying every pair        --runs 4   train each one 4 times
    python -m research.combine --all-inputs          search every input instead of only the run-1 winners

Trying every possible combination is impossible (24 inputs alone make 16 million). So it builds the set one input
at a time, always keeping what works best:

  STEP 1   every input alone on top of the two inputs (support / resistance + candle patterns). With --pairs
           every pair of inputs is tried too.
  STEP 2   the set is built up one input at a time: the best one is added, then every remaining one is tried on
           top of THAT, and so on, until adding more stops helping on both 2025 and 2026. This is done starting
           from nothing (and, with --pairs, from each of the three best pairs). The best result is kept.
  STEP 3   interactions: two inputs multiplied together (the chosen ones with each other, and with support /
           resistance and candle patterns), added the same way while they help.
  FINAL    the chosen set against the two inputs, with fresh training runs, on 2025, 2026 AND 2024. The year 2024
           was never looked at while choosing, so it is the fair check.

It saves after every training run. If it stops, run the same command again.
"""
from __future__ import annotations

import argparse
import json
import math
from itertools import combinations

import numpy as np
import pandas as pd

from engine.markets import MARKETS
from . import idea_lab as L
from . import labels, store
from .league import RESULTS
from .pooled import MAIN
from .simple_model import GROUPS, simple_inputs
from .strategy_league import HOLDOUT_START, new_model, prepare
from .universal import GAP, T25, targets, with_extra

T24 = pd.Timestamp("2024-01-01", tz="UTC")
EXAMS = {"2024": (T24, T25), "2025": (T25, HOLDOUT_START), "2026": (HOLDOUT_START, None)}
PICK = ("2025", "2026")                                    # the years used to choose; 2024 is only for the final check
SKIP = ("crypto_winners_5", "old_winners", "old_combo", "fear_greed_yesterday")


def run(codes: list[str], kind: str, group: str, since: str | None, runs: int, rows: int, shortlist: int, first_runs: int, only: list[str] | None = None, pairs_too: bool = False) -> None:
    prog = RESULTS / "progress" / f"combine_{kind}_{group}_{rows}_{since or 'all'}.json"
    prog.parent.mkdir(parents=True, exist_ok=True)
    done = json.loads(prog.read_text()) if prog.exists() else {}
    L.register_old(codes[0])
    cands = [n for n in L.IDEAS if not n.startswith(SKIP) and (only is None or n in only)]
    tfs, data, cols_of = GROUPS[group][0], [], {}
    for tf in tfs:
        for code in codes:
            df, X, V, _ = prepare(code, tf, *MAIN[tf][:2], mtf=True)
            L.CUR["X"], L.CUR["code"], L.CUR["tf"] = X, code, tf
            parts = [simple_inputs(df, V)]
            for n in cands:
                F = L.IDEAS[n][1](df, V).reindex(V.index).astype("float32").add_prefix(f"idea_{n}__")
                cols_of[n] = list(F.columns)
                parts.append(F)
            M = pd.concat(parts, axis=1)
            for tag, (Hn, barrier) in targets(tf).items():
                data.append((tf, Hn, barrier, M, labels.triple_barrier(df, Hn, barrier)["label"].reindex(M.index)))
        print(f"   {tf}: inputs ready", flush=True)
    cands = [n for n in cands if cols_of[n]]
    key = lambda S, r, e: f"{'+'.join(sorted(S)) or 'BASE'}|{r}|{e}"

    def evaluate(sets: list[tuple], run_ids, exams=PICK, say: str = "") -> None:
        todo_total = sum(key(S, r, e) not in done for S in sets for r in run_ids for e in exams)
        left = todo_total
        for r in run_ids:
            for e in exams:
                missing = [S for S in sets if key(S, r, e) not in done]
                if not missing:
                    continue
                lo, hi = EXAMS[e]
                rng = np.random.default_rng(1100 + 10 * r + list(EXAMS).index(e))
                trX, trY, te = [], [], []
                for tf, Hn, barrier, M, y in data:
                    known = y.notna().to_numpy()
                    ok = known & (M.index < lo - GAP)
                    if since:
                        ok &= M.index >= pd.Timestamp(since, tz=M.index.tz)
                    ok = np.flatnonzero(ok)
                    pick = np.sort(rng.choice(ok, min(rows, int(0.7 * len(ok))), replace=False))
                    trX.append(with_extra(M.iloc[pick], tf, kind, Hn, barrier)); trY.append(y.iloc[pick].astype(int).to_numpy())
                    m = known & (M.index >= lo) & ((M.index < hi - GAP) if hi is not None else True)
                    te.append((with_extra(M[m], tf, kind, Hn, barrier), y[m].astype(int).to_numpy()))
                Xtr, ytr = pd.concat(trX, ignore_index=True), np.concatenate(trY)
                plain = [c for c in Xtr.columns if not c.startswith("idea_")]
                for S in missing:
                    cols = plain + [c for n in S for c in cols_of[n]]
                    model = new_model().fit(Xtr[cols], ytr)
                    w = n_ = 0
                    for Xte, yte in te:
                        pr = model.predict_proba(Xte[cols])[:, 1]
                        sure = np.abs(pr - 0.5) >= 0.05
                        w += int((((pr >= 0.5) == (yte == 1)) & sure).sum()); n_ += int(sure.sum())
                    done[key(S, r, e)] = [w / n_ * 100 if n_ else 50.0, n_]
                    prog.write_text(json.dumps(done))
                    left -= 1
                    if say and (left % 25 == 0 or left < 3):
                        print(f"      {say}: {todo_total - left} of {todo_total} trainings done", flush=True)

    acc = lambda S, r, e: done[key(S, r, e)][0]

    def gain(S: tuple, B: tuple, run_ids, exams=PICK) -> dict:
        return {e: np.array([acc(S, r, e) - acc(B, r, e) for r in run_ids]) for e in exams}

    def good(d: dict) -> bool:                              # better in most runs on BOTH years
        need = math.ceil(0.75 * len(next(iter(d.values()))))
        return all(v.mean() > 0.1 and int((v > 0).sum()) >= need for v in d.values())

    worth = lambda d: min(v.mean() for v in d.values())     # an input is only as good as its WORSE year

    show = lambda S: " + ".join(c.replace("old_", "") for c in S)
    R = range(runs)
    seeds: list[tuple] = [()]
    if only is not None:                                    # the winners of run 1, each alone (and every pair if asked)
        short = cands
        pairs = list(combinations(short, 2)) if pairs_too else []
        print(f"\n🔎 {kind.upper()} · combining the {len(short)} inputs that improved in run 1: {', '.join(c.replace('old_', '') for c in short)}", flush=True)
        if pairs:
            print(f"   STEP 1 · every pair ({len(pairs)}) · {first_runs} run(s)", flush=True)
            evaluate([()] + pairs, range(first_runs), say="step 1")
        if pairs:
            top = sorted(pairs, key=lambda S: -worth(gain(S, (), range(first_runs))))[:10]
            print("   best pairs:")
            for S in top:
                d = gain(S, (), range(first_runs))
                print(f"      {show(S):<44}" + " · ".join(f"{e} {d[e].mean():+.2f}" for e in PICK), flush=True)
            seeds += top[:3]                                # the search also starts from the three best pairs
    else:                                                   # ── step 1: every input alone ──
        print(f"\n🔎 STEP 1 · {kind.upper()} · {len(cands)} inputs, each alone on top of the two inputs · {first_runs} runs", flush=True)
        evaluate([()] + [(c,) for c in cands], range(first_runs), say="step 1")
        rank = sorted(cands, key=lambda c: -worth(gain((c,), (), range(first_runs))))
        short = [c for c in rank if worth(gain((c,), (), range(first_runs))) > 0][:shortlist]
        print(f"   shortlist ({len(short)}): " + ", ".join(f"{c.replace('old_', '')} {worth(gain((c,), (), range(first_runs))):+.2f}" for c in short), flush=True)

    def grow(chosen: tuple, pool: list[str], tag: str) -> tuple:   # add the best one, again and again
        step = 0
        while True:
            rest = [c for c in pool if c not in chosen]
            if not rest:
                return chosen
            step += 1
            evaluate([chosen] + [chosen + (c,) for c in rest], R, say=f"{tag}, round {step}")
            best = max(rest, key=lambda c: worth(gain(chosen + (c,), chosen, R)))
            d = gain(chosen + (best,), chosen, R)
            line = " · ".join(f"{e} {d[e].mean():+.2f} ({int((d[e] > 0).sum())} of {runs})" for e in PICK)
            if not good(d):
                print(f"   {tag}: the best addition would be {best.replace('old_', '')} ({line}): not enough, stops here", flush=True)
                return chosen
            chosen += (best,)
            now = " / ".join(f"{np.mean([acc(chosen, r, e) for r in R]):.1f}%" for e in PICK)
            print(f"   {tag}: added {best.replace('old_', '')} ({line}) → model now {now}", flush=True)

    # ── step 2: build the set up, from nothing and from each of the best pairs; keep the best result ──
    print(f"\n🔎 COMBINING · one input added at a time, keeping the best each round · {runs} run(s)", flush=True)
    results = []
    for i, seed in enumerate(seeds):
        if seed:
            evaluate([(), seed], R)
            if not good(gain(seed, (), R)):
                print(f"   start {i + 1} ({show(seed)}): this pair does not hold up with {runs} runs, skipped", flush=True)
                continue
        results.append(grow(seed, short, f"start {i + 1}" + (f" ({show(seed)})" if seed else " (nothing)")))
    results = [S for S in results if S]
    chosen = max(results, key=lambda S: worth(gain(S, (), R))) if results else ()
    # ── step 3: interactions = two inputs multiplied together, so the model sees them as ONE signal ──
    if chosen:
        own = [c for n in chosen for c in cols_of[n]]
        seen, inter = set(), []
        for tf, Hn, barrier, M, y in data:
            if id(M) in seen:
                continue
            seen.add(id(M))
            extra = {}
            for x, y_ in list(combinations(own, 2)) + [(x, b) for x in own for b in ("cdl_sum", "sr_at_sup", "sr_at_res")]:
                n = f"x_{x.split('__')[-1]}*{y_.split('__')[-1]}"
                extra[f"idea_{n}__v"] = (M[x] * M[y_]).astype("float32")
                cols_of[n] = [f"idea_{n}__v"]
                if n not in inter:
                    inter.append(n)
            for c, v in extra.items():
                M[c] = v
        print(f"\n🔎 STEP 3 · interactions · {len(inter)} of them (chosen inputs with each other, and with support / resistance and candle patterns)", flush=True)
        chosen = grow(chosen, inter, "interactions")
    # ── final: fresh runs, and the year that was never used to choose ──
    print(f"\n🏁 FINAL · {kind.upper()} · {', '.join(codes)} · {', '.join(tfs)} · learning from {since or 'all history'} · right when ≥ 55% sure")
    if not chosen:
        print("   Nothing could be added: no input improved the two-input model on both 2025 and 2026.")
        return
    F = range(100, 108)
    evaluate([(), chosen], F, exams=tuple(EXAMS), say="final check")
    print(f"   chosen inputs ({len(chosen)}): {show(chosen)}")
    print(f"   {'':<28}{'2024 (never used to choose)':<32}{'2025':<26}{'2026':<26}")
    for name, S in (("two inputs only", ()), ("two inputs + chosen", chosen)):
        print(f"   {name:<28}" + "".join((lambda g: f"{g.mean():.1f}%  ({g.min():.1f} – {g.max():.1f})")(np.array([acc(S, r, e) for r in F])).ljust(32 if e == "2024" else 26) for e in EXAMS))
    d = gain(chosen, (), F, tuple(EXAMS))
    print(f"   {'gain (runs better of 8)':<28}" + "".join(f"{d[e].mean():+.2f} points  ({int((d[e] > 0).sum())} of 8)".ljust(32 if e == "2024" else 26) for e in EXAMS))
    print("   2024 is the fair check: if the gain is there too, it is real. If only 2025 and 2026 gain, it was fitted to them.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["gold", "forex", "crypto"], help="one kind of market (default: all three, gold first)")
    ap.add_argument("--since", help="learn only from candles on or after this date (default: 2017-09-01 for crypto, all history otherwise)")
    ap.add_argument("--group", choices=list(GROUPS), default="long")
    ap.add_argument("--runs", type=int, default=1, help="training runs per combination from step 2 on")
    ap.add_argument("--first-runs", type=int, default=1, help="training runs per input in step 1")
    ap.add_argument("--shortlist", type=int, default=12, help="how many of the best inputs go on to step 2")
    ap.add_argument("--rows", type=int, default=30000, help="learning examples per market × candle size × look-ahead")
    ap.add_argument("--all-inputs", action="store_true", help="search every input, not only the ones that improved in run 1")
    ap.add_argument("--no-pairs", action="store_true", help="skip trying every pair (shorter)")
    ap.add_argument("--pairs", action="store_true", help=argparse.SUPPRESS)      # pairs are on by default now
    a = ap.parse_args()
    for kind in ([a.only] if a.only else ["gold", "forex", "crypto"]):          # every kind of market, gold first
        codes = [m for m in MARKETS if MARKETS[m].kind == kind and (store.PRICES / f"{m}_5m.parquet").exists()]
        if not codes:
            print(f"\n🧩 {kind.upper()}: no price history on this computer, skipped", flush=True)
            continue
        since = a.since or ("2017-09-01" if kind == "crypto" else None)
        print(f"\n🧩 BEST COMBINATION · {kind.upper()} · learning from {since or 'all history'}", flush=True)
        only = None
        if not a.all_inputs:
            L.register_old(codes[0])
            only = L.winners(kind, a.group, 60000)
            if not only:
                print(f"   No run-1 winners saved for {kind} on this computer. Run  python -m research.idea_lab --old  first, or add --all-inputs.", flush=True)
                continue
        run(codes, kind, a.group, since, a.runs, a.rows, a.shortlist, a.first_runs, only, not a.no_pairs)
