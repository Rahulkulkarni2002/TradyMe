"""Buy vs sell PRESSURE inside each candle (order flow) as extra inputs for the model. Crypto only.

    python -m research.flow --download            (once: Binance's free archive, a few minutes)
    python -m research.flow                       (BTC ETH SOL XRP · 1h and 15m · with vs without, 2026 only)

What is new: Binance records, for every candle, how much of the volume was AGGRESSIVE BUYING (a buyer who did not
wait and paid the seller's price) and how many separate trades there were. A candle can close green on weak buying
or red on weak selling; price alone cannot show that.

Inputs made from it (all known when the candle closes, nothing peeks ahead):
  fl_imb          buying minus selling pressure in this candle (−0.5 = all selling … +0.5 = all buying)
  fl_imb_4/16     the same over the last 4 and 16 candles
  fl_imb_z        is this candle's pressure unusual for the last day
  fl_imb_end      the pressure in the last 5 minutes of the candle
  fl_against_4    price went one way over 4 candles while the pressure went the other (a move that may fail)
  fl_trades_z     unusually many or few trades
  fl_size_z       unusually big or small average trade (big players)

Fair test: one model for the four coins per candle size, learn up to the end of 2025, test on 2026 only.
  A = today's inputs · B = today's inputs + the pressure inputs
"""
from __future__ import annotations

import argparse
import io
import json
import zipfile

import numpy as np
import pandas as pd
import requests

from engine.data.base import tf_seconds
from engine.markets import MARKETS
from . import labels, store
from .league import RESULTS
from .pooled import MAIN
from .sources.binance_vision import BASE
from .sr_features import score
from .strategy_league import HOLDOUT_START, agreement, model_inputs, new_model, prepare
from .universal import GAP, targets, with_extra

FLOW = store.PRICES.parent / "flow"
SYMBOLS = {"BTC": ("BTCUSDT", "2017-08"), "ETH": ("ETHUSDT", "2017-08"), "XRP": ("XRPUSDT", "2018-05"), "SOL": ("SOLUSDT", "2020-08")}


def _month(symbol: str, period: str, kind: str, s: requests.Session) -> pd.DataFrame | None:
    r = s.get(f"{BASE}/{kind}/klines/{symbol}/5m/{symbol}-5m-{period}.zip", timeout=60)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    raw = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[0, 5, 8, 9], names=["t", "volume", "trades", "buy"])
    raw = raw[pd.to_numeric(raw["t"], errors="coerce").notna()]
    t = raw.pop("t").astype("int64")
    t = t.where(t < 10 ** 14, t // 1000)                     # microseconds since 2025
    raw.index = pd.to_datetime(t, unit="ms", utc=True)
    return raw.astype(float)


def download(codes: list[str]) -> None:
    FLOW.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    s.headers["User-Agent"] = store.USER_AGENT
    now = pd.Timestamp.now(tz="UTC")
    for code in codes:
        symbol, first = SYMBOLS[code]
        parts = []
        for m in pd.date_range(pd.Timestamp(first, tz="UTC"), now, freq="MS"):
            df = _month(symbol, m.strftime("%Y-%m"), "monthly", s)
            if df is None and (now - m).days < 40:              # the unfinished month: day by day
                days = [_month(symbol, d.strftime("%Y-%m-%d"), "daily", s) for d in
                        pd.date_range(m, min(m + pd.offsets.MonthBegin(1), now.normalize()), freq="D", inclusive="left")]
                days = [d for d in days if d is not None]
                df = pd.concat(days) if days else None
            if df is not None:
                parts.append(df)
        out = pd.concat(parts).sort_index()
        out = out[~out.index.duplicated()]
        out.to_parquet(FLOW / f"{code}_5m.parquet")
        print(f"   ✅ {code}: {len(out):,} candles with buy / sell volume, {out.index[0]:%b %Y} → {out.index[-1]:%d %b %Y}", flush=True)


def build(code: str, df: pd.DataFrame, tf: str) -> pd.DataFrame:
    f5 = pd.read_parquet(FLOW / f"{code}_5m.parquet")
    sec = tf_seconds(tf)
    big = f5.resample(f"{sec}s", label="left", closed="left", origin="epoch").sum().reindex(df.index)
    last = f5.resample(f"{sec}s", label="left", closed="left", origin="epoch").last().reindex(df.index)
    vol, buy, trades = big["volume"].replace(0, np.nan), big["buy"], big["trades"].replace(0, np.nan)
    day = max(4, int(86400 / sec))
    F = pd.DataFrame(index=df.index)
    F["fl_imb"] = buy / vol - 0.5
    for n in (4, 16):
        F[f"fl_imb_{n}"] = buy.rolling(n).sum() / vol.rolling(n).sum() - 0.5
    F["fl_imb_z"] = (F["fl_imb"] - F["fl_imb"].rolling(day).mean()) / F["fl_imb"].rolling(day).std()
    F["fl_imb_end"] = last["buy"] / last["volume"].replace(0, np.nan) - 0.5
    move = np.sign(df["close"] - df["close"].shift(4))
    F["fl_against_4"] = -move * F["fl_imb_4"]                 # positive = price moved against the pressure
    lt = np.log(trades)
    F["fl_trades_z"] = (lt - lt.rolling(day).mean()) / lt.rolling(day).std()
    size = np.log(vol / trades)
    F["fl_size_z"] = (size - size.rolling(day * 7).mean()) / size.rolling(day * 7).std()
    return F.replace([np.inf, -np.inf], np.nan).astype("float32")


def run(codes: list[str], tf: str, rows: int) -> list[dict]:
    rng = np.random.default_rng(7)
    trX, trY, test = [], [], []
    for code in codes:
        df, X, V, _ = prepare(code, tf, *MAIN[tf][:2], mtf=True)
        M = pd.concat([model_inputs(V, agreement(V), X).astype("float32"), build(code, df, tf).reindex(V.index)], axis=1)
        for tag, (Hn, barrier) in targets(tf).items():
            y = labels.triple_barrier(df, Hn, barrier)["label"].reindex(M.index)
            known = y.notna().to_numpy()
            ok = np.flatnonzero(known & (M.index < HOLDOUT_START - GAP))
            pick = np.sort(rng.choice(ok, min(rows, len(ok)), replace=False))
            trX.append(with_extra(M.iloc[pick], tf, "crypto", Hn, barrier))
            trY.append(y.iloc[pick].astype(int).to_numpy())
            m26 = known & (M.index >= HOLDOUT_START)
            if m26.sum() >= 100:
                test.append((f"{code}_{tf}{tag}", with_extra(M[m26], tf, "crypto", Hn, barrier), y[m26].astype(int).to_numpy()))
        print(f"   {code} {tf}: inputs ready", flush=True)
    Xtr, ytr = pd.concat(trX, ignore_index=True), np.concatenate(trY)
    fl = [c for c in Xtr.columns if c.startswith("fl_")]
    base = [c for c in Xtr.columns if c not in fl]
    fits = {"A": (new_model().fit(Xtr[base], ytr), base), "B": (new_model().fit(Xtr, ytr), list(Xtr.columns))}
    out = []
    for name, Xte, yte in test:
        row = {"model": name, "timeframe": tf}
        for k, (mdl, cols) in fits.items():
            row[k] = score(mdl.predict_proba(Xte[cols])[:, 1], yte)
        out.append(row)
    pct = lambda v: "  —  " if v is None else f"{v * 100:5.1f}"
    print(f"\n📊 {tf} · 2026 only · % right · A = today's {len(base)} inputs · B = + {len(fl)} buy / sell pressure inputs")
    print(f"   {'model':<14}{'all predictions':<18}{'when ≥ 55% sure (count)':<32}{'when ≥ 60% sure (count)'}")
    for r in out:
        print(f"   {r['model']:<14}" + f"{pct(r['A']['right_all'])}  {pct(r['B']['right_all'])}".ljust(18)
              + "  ".join(f"{pct(r[k]['right_55'])} ({r[k]['n_55']:>5})" for k in "AB").ljust(32)
              + "  ".join(f"{pct(r[k]['right_60'])} ({r[k]['n_60']:>5})" for k in "AB"))
    for k in "AB":
        n55 = sum(r[k]["n_55"] for r in out if r[k]["right_55"] is not None)
        w55 = sum(r[k]["right_55"] * r[k]["n_55"] for r in out if r[k]["right_55"] is not None)
        n60 = sum(r[k]["n_60"] for r in out if r[k]["right_60"] is not None)
        w60 = sum(r[k]["right_60"] * r[k]["n_60"] for r in out if r[k]["right_60"] is not None)
        print(f"   {k}: all {np.mean([r[k]['right_all'] for r in out]) * 100:.2f}% · ranking skill "
              f"{np.mean([r[k]['auc'] for r in out]):.4f} · ≥55% sure {w55 / max(n55, 1) * 100:.1f}% of {n55:,} · "
              f"≥60% sure {w60 / max(n60, 1) * 100:.1f}% of {n60:,}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true", help="download the buy / sell volume history from Binance")
    ap.add_argument("--markets", nargs="+", default=list(SYMBOLS))
    ap.add_argument("--timeframes", nargs="+", default=["1h", "15m"])
    ap.add_argument("--rows", type=int, default=40000)
    a = ap.parse_args()
    codes = [c.upper() for c in a.markets if c.upper() in SYMBOLS]
    if a.download:
        download(codes)
    else:
        codes = [c for c in codes if (FLOW / f"{c}_5m.parquet").exists() and (store.PRICES / f"{c}_5m.parquet").exists()]
        if not codes:
            raise SystemExit("Run  python -m research.flow --download  first (and  python download_history.py --only crypto).")
        res = []
        for tf in a.timeframes:
            res += run(codes, tf, a.rows)
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / f"flow_{'-'.join(codes)}.json").write_text(json.dumps(res, indent=1, default=float))
