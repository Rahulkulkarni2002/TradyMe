"""Rahul's test: LEARN FROM 6 MONTHS, PREDICT THE NEXT 6 MONTHS, for every year.   (only a test: changes nothing in the app)

    python -m research.half_years                 all markets: gold first, then forex, then crypto
    python -m research.half_years --only gold     one kind of market
    python -m research.half_years --idea macro_daily     the same, plus a fifth column with one extra input added
    python -m research.half_years --sure          WHEN is the model right: by how sure it was, and by how far ahead it predicts

For every year since 2015: the model studies January to June, then predicts July to December of the same year, which
it has never seen. This is done three times, so you can see what each input is worth:

    support / resistance only   ·   candle patterns only   ·   both together

Next to it, for comparison, is the same exam when the model may study EVERYTHING before July (all earlier years too).
If a column stays above 50% year after year, that input really works. If it jumps above and below 50%, it is luck.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from engine.markets import MARKETS
from . import labels, store
from .pooled import MAIN
from .simple_model import GROUPS, simple_inputs
from .strategy_league import new_model, prepare
from .universal import GAP, targets, with_extra

SETS = {"support / resistance": ("sr_",), "candle patterns": ("cdl_",), "both": ("sr_", "cdl_", "at_")}
CAP = 30000                                                  # most learning examples per market × candle size × look-ahead


def run(codes: list[str], kind: str, group: str, first_year: int, idea: str | None = None, other: str | None = None) -> None:
    extra = "with idea" if idea else ("other model" if other else None)      # the fifth column: one more input, or another kind of model
    tfs, data = GROUPS[group][0], []
    for tf in tfs:
        for code in codes:
            df, X, V, _ = prepare(code, tf, *MAIN[tf][:2], mtf=True)
            M = simple_inputs(df, V)
            if idea:                                         # one extra input from the idea lab, as a fifth column
                from . import idea_lab as L
                L.CUR["X"], L.CUR["code"], L.CUR["tf"] = X, code, tf
                M = pd.concat([M, L.IDEAS[idea][1](df, V).reindex(M.index).astype("float32").add_prefix("idea_")], axis=1)
            for tag, (Hn, barrier) in targets(tf).items():
                data.append((tf, Hn, barrier, M, labels.triple_barrier(df, Hn, barrier)["label"].reindex(M.index)))
        print(f"   {tf}: inputs ready", flush=True)
    tz = data[0][3].index.tz
    last = max(d[3].index.max() for d in data)
    print(f"\n📅 6 MONTHS → NEXT 6 MONTHS · {kind.upper()} · {', '.join(codes)} · {', '.join(tfs)} · right when ≥ 55% sure (number of sure calls)")
    print(f"   {'year':<7}" + "".join(f"{n:<26}" for n in SETS) + f"{'both, EVERYTHING before July':<34}" + (f"both + {idea}, EVERYTHING before July" if idea else (f"both, {other}, EVERYTHING before July" if other else "")))
    rng, totals = np.random.default_rng(5), {}
    for year in range(first_year, last.year + 1):
        start, mid, end = (pd.Timestamp(d, tz=tz) for d in (f"{year}-01-01", f"{year}-07-01", f"{year + 1}-01-01"))
        if last < mid + pd.Timedelta(days=30):
            break
        cells = []
        for name, since in [(n, start) for n in SETS] + [("everything", None)] + ([(extra, None)] if extra else []):
            keep = SETS[name] if name in SETS else SETS["both"] + (("idea_",) if name == "with idea" else ())
            trX, trY, te = [], [], []
            for tf, Hn, barrier, M, y in data:
                known = y.notna().to_numpy()
                ok = known & (M.index < mid - GAP) & ((M.index >= since) if since is not None else True)
                ok = np.flatnonzero(ok)
                if len(ok) > CAP:
                    ok = np.sort(rng.choice(ok, CAP, replace=False))
                m = known & (M.index >= mid) & (M.index < end - GAP)
                if len(ok) < 50 or m.sum() < 20:
                    continue
                trX.append(with_extra(M.iloc[ok], tf, kind, Hn, barrier)); trY.append(y.iloc[ok].astype(int).to_numpy())
                te.append((with_extra(M[m], tf, kind, Hn, barrier), y[m].astype(int).to_numpy()))
            if not trX or len(set(np.concatenate(trY))) < 2:
                cells.append("no data")
                continue
            Xtr = pd.concat(trX, ignore_index=True)
            cols = [c for c in Xtr.columns if c.startswith(keep) or not c.startswith(("sr_", "cdl_", "at_", "idea_"))]
            if name == "other model":
                from .model_choice import KINDS
                model = KINDS[other]().fit(Xtr[cols].astype("float32"), np.concatenate(trY))
            else:
                model = new_model().fit(Xtr[cols], np.concatenate(trY))
            w = n = 0
            for Xte, yte in te:
                pr = model.predict_proba(Xte[cols])[:, 1]
                sure = np.abs(pr - 0.5) >= 0.05
                w += int((((pr >= 0.5) == (yte == 1)) & sure).sum()); n += int(sure.sum())
            t = totals.setdefault(name, [0, 0, 0, 0]); t[0] += w; t[1] += n; t[3] += 1
            t[2] += int(n > 0 and w / n > 0.5)
            cells.append(f"{w / n * 100:.1f}%  ({n:,})" if n else "never sure")
        print(f"   {year:<7}" + "".join(f"{c:<26}" for c in cells[:3]) + f"{cells[3]:<34}" + (cells[4] if extra else ""), flush=True)
    names = list(SETS) + ["everything"] + ([extra] if extra else [])
    print(f"   {'ALL':<7}" + "".join((f"{totals[n][0] / max(totals[n][1], 1) * 100:.1f}%  ({totals[n][1]:,})" if n in totals else "—").ljust(34 if n == "everything" else 26) for n in names))
    print(f"   {'':<7}" + "".join((f"> 50% in {totals[n][2]} of {totals[n][3]} years" if n in totals else "—").ljust(34 if n == "everything" else 26) for n in names))
    print("   In the last year the second half may not be finished yet, so it has fewer calls.", flush=True)


def sure(codes: list[str], kind: str, group: str, first_year: int) -> None:
    """WHEN is the model right? Every year it studies everything before July and predicts July to December. Then the
    calls are sorted: how sure it was, and how far ahead it was predicting."""
    tfs, data = GROUPS[group][0], []
    for tf in tfs:
        for code in codes:
            df, X, V, _ = prepare(code, tf, *MAIN[tf][:2], mtf=True)
            M = simple_inputs(df, V)
            for tag, (Hn, barrier) in targets(tf).items():
                data.append((tf, tag, Hn, barrier, M, labels.triple_barrier(df, Hn, barrier)["label"].reindex(M.index)))
        print(f"   {tf}: inputs ready", flush=True)
    tz, last = data[0][4].index.tz, max(d[4].index.max() for d in data)
    LEVELS = (0.55, 0.60, 0.65, 0.70)
    rng, rows = np.random.default_rng(5), []                 # rows: (year, candle size, look-ahead, how sure, right?)
    for year in range(first_year, last.year + 1):
        mid, end = pd.Timestamp(f"{year}-07-01", tz=tz), pd.Timestamp(f"{year + 1}-01-01", tz=tz)
        if last < mid + pd.Timedelta(days=30):
            break
        trX, trY, te = [], [], []
        for tf, tag, Hn, barrier, M, y in data:
            known = y.notna().to_numpy()
            ok = np.flatnonzero(known & (M.index < mid - GAP))
            if len(ok) > CAP:
                ok = np.sort(rng.choice(ok, CAP, replace=False))
            m = known & (M.index >= mid) & (M.index < end - GAP)
            if len(ok) < 50 or m.sum() < 20:
                continue
            trX.append(with_extra(M.iloc[ok], tf, kind, Hn, barrier)); trY.append(y.iloc[ok].astype(int).to_numpy())
            te.append((tf, tag, with_extra(M[m], tf, kind, Hn, barrier), y[m].astype(int).to_numpy()))
        if not trX:
            continue
        Xtr = pd.concat(trX, ignore_index=True)
        model = new_model().fit(Xtr, np.concatenate(trY))
        for tf, tag, Xte, yte in te:
            pr = model.predict_proba(Xte[Xtr.columns])[:, 1]
            rows.append(pd.DataFrame({"year": year, "tf": tf, "ahead": tag, "sure": np.maximum(pr, 1 - pr), "right": (pr >= 0.5) == (yte == 1)}))
        print(f"   {year} done", flush=True)
    R = pd.concat(rows, ignore_index=True)
    cell = lambda d: f"{d['right'].mean() * 100:.1f}%  ({len(d):,})" if len(d) >= 30 else (f"few  ({len(d)})" if len(d) else "never")
    print(f"\n🎯 WHEN IS IT RIGHT? · {kind.upper()} · {', '.join(codes)} · {', '.join(tfs)} · studies everything before July, predicts July to December")
    print("\n   A · HOW SURE IT WAS: right % (number of calls)")
    print(f"   {'year':<7}{'all calls':<22}" + "".join(f"≥ {int(l * 100)}% sure".ljust(22) for l in LEVELS))
    for year, d in R.groupby("year"):
        print(f"   {year:<7}{cell(d):<22}" + "".join(cell(d[d['sure'] >= l]).ljust(22) for l in LEVELS))
    print(f"   {'ALL':<7}{cell(R):<22}" + "".join(cell(R[R['sure'] >= l]).ljust(22) for l in LEVELS))
    print(f"   {'':<7}{'':<22}" + "".join((lambda g: f"> 50% in {int((g > 0.5).sum())} of {len(g)} years")(R[R['sure'] >= l].groupby('year')['right'].mean()).ljust(22) for l in LEVELS))
    print("\n   B · HOW FAR AHEAD IT PREDICTS (all years together; when ≥ 55% sure)")
    print(f"   {'candles · look-ahead':<24}{'all calls':<22}{'≥ 55% sure':<22}years above 50%")
    for (tf, tag), d in R.groupby(["tf", "ahead"], sort=False):
        s55 = d[d["sure"] >= 0.55]
        g = s55.groupby("year")["right"].mean()
        print(f"   {tf + ' ' + tag.strip('_'):<24}{cell(d):<22}{cell(s55):<22}{int((g > 0.5).sum())} of {len(g)}")
    print("\n   A row or column is only worth using if it stays above 50% in most years AND has enough calls.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["gold", "forex", "crypto"], help="one kind of market (default: all three, gold first)")
    ap.add_argument("--group", choices=list(GROUPS), default="long", help="long = 1h and 3h (default), short = 5m to 30m")
    ap.add_argument("--from-year", type=int, default=2015)
    ap.add_argument("--idea", help="add one input from the idea lab as a fifth column, e.g. macro_daily")
    ap.add_argument("--model", help='another kind of model from research/model_choice.py as a fifth column, e.g. "additive boosting (no interactions)"')
    ap.add_argument("--sure", action="store_true", help="WHEN is it right: by how sure the model was, and by how far ahead it predicts")
    a = ap.parse_args()
    for kind in ([a.only] if a.only else ["gold", "forex", "crypto"]):
        codes = [m for m in MARKETS if MARKETS[m].kind == kind and (store.PRICES / f"{m}_5m.parquet").exists()]
        if not codes:
            print(f"\n📅 {kind.upper()}: no price history on this computer, skipped", flush=True)
            continue
        sure(codes, kind, a.group, a.from_year) if a.sure else run(codes, kind, a.group, a.from_year, a.idea, None if a.idea else a.model)
