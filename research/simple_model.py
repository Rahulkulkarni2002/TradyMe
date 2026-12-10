"""A SIMPLE model, as Rahul asked: very few inputs. Only (1) support and resistance, (2) the famous candle patterns.

    python -m research.simple_model                               (every market downloaded here · 1h and 15m)
    python -m research.simple_model --timeframes 5m 10m 15m 30m 1h 3h
    python -m research.simple_model --markets GOLD --timeframes 1h          (on your Mac)
    python -m research.simple_model --train          ← builds THE model the app uses for its up / down arrows:
                                                       one for 1-hour and 3-hour candles, one for 5 to 30 minutes
                                                       (every market downloaded here; the same inputs in both)
    python -m research.simple_model --train --only long        (or: short)
    python -m research.simple_model --chart 8        ← do the 20 chart patterns help? with and without, same samples
    python -m research.simple_model --spread 100     ← how STEADY is the result? trains 100 times on different
                                                       random parts of the history and tests each one on 2026
  One model per KIND of market (crypto, gold, forex), because they behave differently.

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


def simple_inputs(df: pd.DataFrame, V: pd.DataFrame) -> pd.DataFrame:
    """The 31 inputs of the simple model. Used for learning AND live in the app, so they always match.
    V = any table that has the candle-pattern votes as columns (the vote table, or the app's full input table)."""
    S = sr_inputs(df).reindex(V.index)
    P = pattern_inputs(df, V)
    C = pd.DataFrame({"at_bull_sup": (P["cdl_sum"] > 0) * (S["sr_at_sup"] > 0), "at_bear_res": (P["cdl_sum"] < 0) * (S["sr_at_res"] > 0),
                      "at_ind_sup": P["cdl_indecision"] * (S["sr_at_sup"] > 0), "at_ind_res": P["cdl_indecision"] * (S["sr_at_res"] > 0)},
                     index=V.index).astype("float32")
    return pd.concat([S, P, C], axis=1)


# Two copies with exactly the same inputs: the bigger candles (where it tested well in two unseen years) and the
# shorter candles (where it tested close to a coin flip). Kept apart so the short candles cannot disturb the others.
GROUPS = {"long": (("1h", "3h"), "SIMPLE.joblib"), "short": (("5m", "10m", "15m", "30m"), "SIMPLE_SHORT.joblib")}
SIMPLE_TFS = GROUPS["long"][0]


def train(codes: list[str], rows: int, group: str = "long", kind: str | None = None, since: str | None = None, extra: list[str] | None = None) -> None:
    """THE model for the app's up / down arrows: learns up to the end of 2025, scored on 2026 only.
    kind = "crypto" / "gold" / "forex": one model per KIND of market (they behave differently: a model that learned
    all eight markets together scored 50.6% on confident 1-hour and 3-hour calls, the crypto-only one 54.5%)."""
    SIMPLE_TFS, filename = GROUPS[group]
    if kind:
        filename = filename.replace(".joblib", f"_{kind}.joblib")
    import joblib
    from .strategy_league import MODELS
    rng = np.random.default_rng(7)
    trX, trY, tests, cols = [], [], [], None
    for tf in SIMPLE_TFS:
        for code in codes:
            kind = MARKETS[code].kind
            df, X, V, _ = prepare(code, tf, *MAIN[tf][:2], mtf=True)
            M = simple_inputs(df, V)
            for c in extra or []:                           # extra inputs that passed research/combine.py (e.g. roc_12)
                M[c] = (X[c] if c in X else V[c]).reindex(M.index).astype("float32")
            for tag, (Hn, barrier) in targets(tf).items():
                y = labels.triple_barrier(df, Hn, barrier)["label"].reindex(M.index)
                known = y.notna().to_numpy()
                learn = known & (M.index < HOLDOUT_START - GAP)
                if since:                                   # leave out the oldest history (it hurt crypto: research/history_test.py)
                    learn &= M.index >= pd.Timestamp(since, tz=M.index.tz)
                ok = np.flatnonzero(learn)
                pick = np.sort(rng.choice(ok, min(rows, len(ok)), replace=False))
                Xi = with_extra(M.iloc[pick], tf, kind, Hn, barrier)
                cols = cols or list(Xi.columns)
                trX.append(Xi[cols]); trY.append(y.iloc[pick].astype(int).to_numpy())
                m26 = known & (M.index >= HOLDOUT_START)
                if m26.sum() >= 100:
                    tests.append((f"{code}_{tf}{tag}", with_extra(M[m26], tf, kind, Hn, barrier)[cols], y[m26].astype(int).to_numpy()))
            print(f"   {code} {tf}: inputs ready", flush=True)
    Xtr, ytr = pd.concat(trX, ignore_index=True), np.concatenate(trY)
    print(f"🏋️  learning from {len(Xtr):,} examples, {len(cols)} inputs…", flush=True)
    model = new_model().fit(Xtr, ytr)
    scores = {}
    print(f"\n📊 2026 only · UP or DOWN · the simple model (support / resistance + candle patterns) · {', '.join(SIMPLE_TFS)}")
    print(f"   {'market · candles · look-ahead':<32}{'right, all':<12}{'right when ≥ 55% sure':<26}ranking skill")
    for name, Xte, yte in tests:
        p = model.predict_proba(Xte)[:, 1]
        right = (p >= 0.5) == (yte == 1)
        sure = np.abs(p - 0.5) >= 0.05
        s = {"right_all": float(right.mean()), "right_55": float(right[sure].mean()) if sure.sum() >= 30 else None,
             "n_55": int(sure.sum()), "n": int(len(yte)), "auc": float(roc_auc_score(yte, p))}
        scores[name] = s
        r55 = f"{s['right_55'] * 100:.1f}% of {s['n_55']:,}" if s["right_55"] is not None else "never that sure"
        print(f"   {name:<32}{s['right_all'] * 100:<12.1f}{r55:<26}{s['auc']:.3f}", flush=True)
    n55 = sum(s["n_55"] for s in scores.values() if s["right_55"] is not None)
    w55 = sum(s["right_55"] * s["n_55"] for s in scores.values() if s["right_55"] is not None)
    print(f"   all together: right when ≥ 55% sure {w55 / max(n55, 1) * 100:.1f}% of {n55:,} predictions")
    for tf in SIMPLE_TFS:
        part = [s for k, s in scores.items() if f"_{tf}_" in k and s["right_55"] is not None]
        n = sum(s["n_55"] for s in part)
        if n:
            print(f"   {tf:<4} right when ≥ 55% sure {sum(s['right_55'] * s['n_55'] for s in part) / n * 100:.1f}% of {n:,} · "
                  f"right, all {np.mean([s['right_all'] for k, s in scores.items() if f'_{tf}_' in k]) * 100:.1f}%")
    out = MODELS / "universal"
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "columns": cols, "universal": True, "simple": True, "timeframes": list(SIMPLE_TFS),
                 "markets": codes, "extra_inputs": list(extra or []), "trained_since": since, "trained_until": str(HOLDOUT_START.date()), "scores": scores}, out / filename, compress=3)
    print(f"💾 saved {out / filename}  ({(out / filename).stat().st_size / 1e6:.1f} MB) — restart TradyMe to use it")


CHART = [k for k, v in INFO.items() if v[1] == "chart"]          # the 12 chart patterns already in the project


def chart_inputs(df: pd.DataFrame, V: pd.DataFrame) -> pd.DataFrame:
    """THIRD kind of input: 20 chart patterns, each +1 (bullish) / −1 (bearish) / 0, held for 6 candles after it
    completes: the 12 older ones (head and shoulders, double top / bottom, wedges, triangles, flags, pennants) and the
    8 from research/more_patterns.py (triple top / bottom, symmetrical triangle, rectangle, cup and handle, rounding
    bottom, channel, broadening), plus their sum."""
    from . import more_patterns
    C = pd.concat([V[[c for c in CHART if c in V]].astype("float32"), more_patterns.inputs(df).reindex(V.index)], axis=1)
    C["pat_sum"] = C.sum(axis=1)
    return C


def compare_chart(codes: list[str], rows: int, group: str = "long", runs: int = 8) -> None:
    """Do the 20 chart patterns help? The SAME random training sample is used for both versions in every run, so the
    only difference is the chart patterns. Two unseen years: learn up to 2024 → test 2025, learn up to 2025 → 2026."""
    tfs = GROUPS[group][0]
    data = []
    for tf in tfs:
        for code in codes:
            df, X, V, _ = prepare(code, tf, *MAIN[tf][:2], mtf=True)
            M = pd.concat([simple_inputs(df, V), chart_inputs(df, V)], axis=1)
            for tag, (Hn, barrier) in targets(tf).items():
                y = labels.triple_barrier(df, Hn, barrier)["label"].reindex(M.index)
                data.append((tf, MARKETS[code].kind, Hn, barrier, M, y))
        print(f"   {tf}: inputs ready", flush=True)
    pat = [c for c in data[0][4].columns if c.startswith("pat_")]
    old12 = [c for c in pat if c in CHART]
    versions = {"S/R + candle patterns (now)": [], "+ the 12 older chart patterns": old12, "+ all 20 chart patterns": pat}
    exams = {"2025": (T25, HOLDOUT_START), "2026": (HOLDOUT_START, None)}
    res = {v: {e: [] for e in exams} for v in versions}
    print(f"\n📐 {', '.join(codes)} · {', '.join(tfs)} · right when ≥ 55% sure · {runs} random training samples, the same for every version")
    from .league import RESULTS
    prog = RESULTS / "progress" / f"chart_{'-'.join(codes)}_{group}_{rows}.json"
    prog.parent.mkdir(parents=True, exist_ok=True)
    done = json.loads(prog.read_text()) if prog.exists() else {}          # finished runs, so a stopped test can go on
    for run_ in range(runs):
        if str(run_) in done:
            for v in versions:
                for e in exams:
                    res[v][e].append(tuple(done[str(run_)][v][e]))
            print(f"   … run {run_ + 1} of {runs} already done", flush=True)
            continue
        rng = np.random.default_rng(500 + run_)
        for exam, (a, b) in exams.items():
            trX, trY, te = [], [], []
            for tf, kind, Hn, barrier, M, y in data:
                known = y.notna().to_numpy()
                ok = np.flatnonzero(known & (M.index < a - GAP))
                pick = np.sort(rng.choice(ok, min(rows, int(0.7 * len(ok))), replace=False))
                trX.append(with_extra(M.iloc[pick], tf, kind, Hn, barrier)); trY.append(y.iloc[pick].astype(int).to_numpy())
                m = known & (M.index >= a) & ((M.index < b - GAP) if b is not None else True)
                te.append((with_extra(M[m], tf, kind, Hn, barrier), y[m].astype(int).to_numpy()))
            Xtr, ytr = pd.concat(trX, ignore_index=True), np.concatenate(trY)
            for vname, extra in versions.items():
                cols = [c for c in Xtr.columns if not c.startswith("pat_")] + extra
                model = new_model().fit(Xtr[cols], ytr)
                w = n_ = 0
                for Xte, yte in te:
                    pr = model.predict_proba(Xte[cols])[:, 1]
                    sure = np.abs(pr - 0.5) >= 0.05
                    w += int((((pr >= 0.5) == (yte == 1)) & sure).sum()); n_ += int(sure.sum())
                res[vname][exam].append((w / n_ * 100 if n_ else np.nan, n_))
        done[str(run_)] = {v: {e: list(res[v][e][-1]) for e in exams} for v in versions}
        prog.write_text(json.dumps(done, default=float))
        print(f"   … run {run_ + 1} of {runs} done", flush=True)
    print(f"\n   {'inputs':<34}{'count':<7}{'2025: average (lowest – highest)':<38}{'2026: average (lowest – highest)':<38}confident calls a year")
    base = {e: np.array([x[0] for x in res["S/R + candle patterns (now)"][e]]) for e in exams}
    for vname, extra in versions.items():
        cells = ""
        for e in exams:
            g = np.array([x[0] for x in res[vname][e]])
            cells += f"{np.nanmean(g):.1f}%  ({np.nanmin(g):.1f} – {np.nanmax(g):.1f})".ljust(38)
        n26 = int(np.mean([x[1] for x in res[vname]["2026"]]))
        print(f"   {vname:<34}{31 + len(extra):<7}{cells}{n26:,}")
    for vname in list(versions)[1:]:
        d = {e: np.array([x[0] for x in res[vname][e]]) - base[e] for e in exams}
        print(f"   {vname}: better than now in {int((d['2025'] > 0).sum())} of {runs} runs on 2025 (average {np.nanmean(d['2025']):+.2f} points) · "
              f"{int((d['2026'] > 0).sum())} of {runs} runs on 2026 (average {np.nanmean(d['2026']):+.2f} points)")
    (RESULTS / f"simple_chart_{'-'.join(codes)}_{group}.json").write_text(json.dumps(res, indent=1, default=float))


def spread(codes: list[str], rows: int, group: str = "long", runs: int = 6) -> None:
    """How STEADY is the result? The same model is trained several times, each time on a different random sample of
    the learning examples (a random 70% of each market's history) and once on ALL of them, and each is scored on 2026. If the score moves by several
    points between runs, a single good number cannot be trusted; the average and the range are the honest answer."""
    tfs = GROUPS[group][0]
    data = []                                              # (tf, kind, H, barrier, M, y)
    for tf in tfs:
        for code in codes:
            df, X, V, _ = prepare(code, tf, *MAIN[tf][:2], mtf=True)
            M = simple_inputs(df, V)
            for tag, (Hn, barrier) in targets(tf).items():
                y = labels.triple_barrier(df, Hn, barrier)["label"].reindex(M.index)
                data.append((tf, MARKETS[code].kind, Hn, barrier, M, y))
        print(f"   {tf}: inputs ready", flush=True)
    test = []
    for tf, kind, Hn, barrier, M, y in data:
        m26 = y.notna().to_numpy() & (M.index >= HOLDOUT_START)
        test.append((tf, with_extra(M[m26], tf, kind, Hn, barrier), y[m26].astype(int).to_numpy()))
    print(f"\n🎲 {', '.join(codes)} · {', '.join(tfs)} · 2026 only · right when ≥ 55% sure, for each training run")
    print(f"   {'run':<34}{'all':<22}" + "".join(f"{tf:<22}" for tf in tfs))
    got, per_tf = [], {}
    from .league import RESULTS
    prog = RESULTS / "progress" / f"spread_{'-'.join(codes)}_{group}_{rows}.json"
    prog.parent.mkdir(parents=True, exist_ok=True)
    done = json.loads(prog.read_text()) if prog.exists() else {}          # finished runs, so a stopped test can go on
    for run_ in range(runs + 1):
        key = "all" if run_ == runs else str(run_)
        if key in done:
            tot = done[key]
        else:
            rng = np.random.default_rng(100 + run_)
            trX, trY = [], []
            for tf, kind, Hn, barrier, M, y in data:
                ok = np.flatnonzero(y.notna().to_numpy() & (M.index < HOLDOUT_START - GAP))
                # each run: a different random 70% of this market's history (never more than `rows`), so runs really differ
                pick = ok if run_ == runs else np.sort(rng.choice(ok, min(rows, int(0.7 * len(ok))), replace=False))
                trX.append(with_extra(M.iloc[pick], tf, kind, Hn, barrier)); trY.append(y.iloc[pick].astype(int).to_numpy())
            Xtr = pd.concat(trX, ignore_index=True)
            model = new_model().fit(Xtr, np.concatenate(trY))
            tot = {"all": [0, 0], **{tf: [0, 0] for tf in tfs}}
            for tf, Xte, yte in test:
                pr = model.predict_proba(Xte[Xtr.columns])[:, 1]
                sure = np.abs(pr - 0.5) >= 0.05
                w = int((((pr >= 0.5) == (yte == 1)) & sure).sum())
                for k in ("all", tf):
                    tot[k][0] += w; tot[k][1] += int(sure.sum())
            done[key] = tot
            prog.write_text(json.dumps(done))
        cell = lambda k: (f"{tot[k][0] / tot[k][1] * 100:.1f}% of {tot[k][1]:,}" if tot[k][1] else "never sure").ljust(22)
        name = "ALL learning examples" if run_ == runs else f"random sample {run_ + 1}"
        if runs <= 12 or run_ == runs or (run_ + 1) % 10 == 0:          # with 100 runs: a line every 10th run
            print(f"   {name:<34}{cell('all')}" + "".join(cell(tf) for tf in tfs), flush=True)
        if tot["all"][1] and run_ < runs:
            got.append(tot["all"][0] / tot["all"][1] * 100)
            for tf in tfs:
                if tot[tf][1]:
                    per_tf.setdefault(tf, []).append(tot[tf][0] / tot[tf][1] * 100)
    if got:
        g = np.array(got)
        print(f"\n   🎯 RESULT of {len(g)} random training runs · {', '.join(codes)} · right when ≥ 55% sure on 2026")
        print(f"      average {g.mean():.1f}% · lowest {g.min():.1f}% · highest {g.max():.1f}% · middle half between "
              f"{np.percentile(g, 25):.1f}% and {np.percentile(g, 75):.1f}%   (a coin flip is 50%)")
        print(f"      better than a coin (above 50%): {int((g > 50).sum())} of {len(g)} runs · above 52%: {int((g > 52).sum())} · "
              f"above 54%: {int((g > 54).sum())} · above 56%: {int((g > 56).sum())}")
        for tf, v in per_tf.items():
            v = np.array(v)
            print(f"      {tf:<4} average {v.mean():.1f}% · lowest {v.min():.1f}% · highest {v.max():.1f}% · above 50% in {int((v > 50).sum())} of {len(v)} runs")
        (RESULTS / f"simple_spread_{'-'.join(codes)}_{group}.json").write_text(json.dumps({"markets": codes, "timeframes": list(tfs), "runs": got, "per_timeframe": per_tf}, indent=1))


def build(code: str, tf: str):
    df, X, V, _ = prepare(code, tf, *MAIN[tf][:2], mtf=True)
    SPC = simple_inputs(df, V)
    S, P, C = SPC, SPC.iloc[:, :0], SPC.iloc[:, :0]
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
    ap.add_argument("--train", action="store_true", help="build the models the app uses for its up / down arrows")
    ap.add_argument("--chart", type=int, default=0, metavar="N",
                    help="do the 20 chart patterns help? N paired training runs, with and without them, on 2025 and 2026")
    ap.add_argument("--spread", type=int, default=0, metavar="N",
                    help="train N times on different random samples and show how much the 2026 score moves")
    ap.add_argument("--since", help="with --train: learn only from candles on or after this date, e.g. 2017-09-01")
    ap.add_argument("--extra", nargs="+", help="with --train: extra inputs on top of the two, e.g. roc_12")
    ap.add_argument("--only", choices=list(GROUPS), help="with --train: only the bigger candles (long) or the shorter ones (short)")
    a = ap.parse_args()
    mk = [m.upper() for m in (a.markets or MARKETS) if (store.PRICES / f"{m.upper()}_5m.parquet").exists()]
    if not mk:
        raise SystemExit("No price history here. Run  python download_history.py  first.")
    if a.chart:
        for kind in sorted({MARKETS[c].kind for c in mk}):
            part = [c for c in mk if MARKETS[c].kind == kind]
            print(f"\n📐 Do the 20 chart patterns help the simple model? · {kind.upper()}", flush=True)
            compare_chart(part, max(a.rows, 60000), a.only or "long", a.chart)
        raise SystemExit(0)
    if a.spread:
        for kind in sorted({MARKETS[c].kind for c in mk}):
            part = [c for c in mk if MARKETS[c].kind == kind]
            print(f"\n🎲 How steady is the simple model? · {kind.upper()} · {a.spread} random samples + all examples", flush=True)
            spread(part, max(a.rows, 60000), a.only or "long", a.spread)
        raise SystemExit(0)
    if a.train:
        kinds = sorted({MARKETS[c].kind for c in mk})
        for g in ([a.only] if a.only else list(GROUPS)):
            for kind in kinds:                              # one model per kind of market
                part = [c for c in mk if MARKETS[c].kind == kind]
                print(f"\n🕯️  SIMPLE model · {kind.upper()}: {', '.join(part)} · candles {', '.join(GROUPS[g][0])} · 5 look-aheads each", flush=True)
                train(part, max(a.rows, 60000) if g == "long" else a.rows, g, kind, a.since, a.extra)
        raise SystemExit(0)
    res = []
    for tf in a.timeframes:
        res.append(run(mk, tf, a.rows))
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / f"simple_model_{'-'.join(mk)}.json").write_text(json.dumps(res, indent=1, default=float))
