"""Rahul's test: LEARN FROM 6 MONTHS, PREDICT THE NEXT 6 MONTHS, for every year.   (only a test: changes nothing in the app)

    python -m research.half_years                 all markets: gold first, then forex, then crypto
    python -m research.half_years --only gold     one kind of market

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


def run(codes: list[str], kind: str, group: str, first_year: int) -> None:
    tfs, data = GROUPS[group][0], []
    for tf in tfs:
        for code in codes:
            df, X, V, _ = prepare(code, tf, *MAIN[tf][:2], mtf=True)
            M = simple_inputs(df, V)
            for tag, (Hn, barrier) in targets(tf).items():
                data.append((tf, Hn, barrier, M, labels.triple_barrier(df, Hn, barrier)["label"].reindex(M.index)))
        print(f"   {tf}: inputs ready", flush=True)
    tz = data[0][3].index.tz
    last = max(d[3].index.max() for d in data)
    print(f"\n📅 6 MONTHS → NEXT 6 MONTHS · {kind.upper()} · {', '.join(codes)} · {', '.join(tfs)} · right when ≥ 55% sure (number of sure calls)")
    print(f"   {'year':<7}" + "".join(f"{n:<26}" for n in SETS) + "both, learning from EVERYTHING before July")
    rng, totals = np.random.default_rng(5), {}
    for year in range(first_year, last.year + 1):
        mid, start, end = (pd.Timestamp(f"{year}-{m}", tz=tz) for m in ("07-01", "01-01")) + (pd.Timestamp(f"{year + 1}-01-01", tz=tz),)
        if last < mid + pd.Timedelta(days=30):
            break
        cells = []
        for name, since in [(n, start) for n in SETS] + [("everything", None)]:
            keep = SETS["both" if name == "everything" else name]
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
            cols = [c for c in Xtr.columns if c.startswith(keep) or not c.startswith(("sr_", "cdl_", "at_"))]
            model = new_model().fit(Xtr[cols], np.concatenate(trY))
            w = n = 0
            for Xte, yte in te:
                pr = model.predict_proba(Xte[cols])[:, 1]
                sure = np.abs(pr - 0.5) >= 0.05
                w += int((((pr >= 0.5) == (yte == 1)) & sure).sum()); n += int(sure.sum())
            t = totals.setdefault(name, [0, 0, 0, 0]); t[0] += w; t[1] += n; t[3] += 1
            t[2] += int(n > 0 and w / n > 0.5)
            cells.append(f"{w / n * 100:.1f}%  ({n:,})" if n else "never sure")
        print(f"   {year:<7}" + "".join(f"{c:<26}" for c in cells[:3]) + cells[3], flush=True)
    names = list(SETS) + ["everything"]
    print(f"   {'ALL':<7}" + "".join((f"{totals[n][0] / max(totals[n][1], 1) * 100:.1f}%  ({totals[n][1]:,})" if n in totals else "—").ljust(26) for n in names))
    print(f"   {'':<7}" + "".join((f"above 50% in {totals[n][2]} of {totals[n][3]} years" if n in totals else "—").ljust(26) for n in names))
    print("   In the last year the second half may not be finished yet, so it has fewer calls.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["gold", "forex", "crypto"], help="one kind of market (default: all three, gold first)")
    ap.add_argument("--group", choices=list(GROUPS), default="long", help="long = 1h and 3h (default), short = 5m to 30m")
    ap.add_argument("--from-year", type=int, default=2015)
    a = ap.parse_args()
    for kind in ([a.only] if a.only else ["gold", "forex", "crypto"]):
        codes = [m for m in MARKETS if MARKETS[m].kind == kind and (store.PRICES / f"{m}_5m.parquet").exists()]
        if not codes:
            print(f"\n📅 {kind.upper()}: no price history on this computer, skipped", flush=True)
            continue
        run(codes, kind, a.group, a.from_year)
