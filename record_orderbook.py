"""📒 Record the ORDER BOOK (who is waiting to buy and sell right now) for Bitcoin, Ethereum, Solana and XRP.

    python record_orderbook.py                 # leave it running in its own Terminal window; stop with Ctrl + C
    python record_orderbook.py --every 5       # a snapshot every 5 seconds instead of 10

Why: every input the model has today is made from finished candles, and those turned out to say almost nothing about
UP or DOWN. Research on short-term moves points at the order book: when far more is waiting to buy than to sell
close to the price, price tends to tick up, and the reverse. There is no free history of it, so it has to be
recorded. After two to four weeks there is enough to test whether it predicts direction.

What is saved, every 10 seconds per coin (small: about 3 MB a day in total):
  time, best bid, best ask, spread, micro-price (the price leaning towards the heavier side),
  imbalance of the top 5 / 10 / 20 / 50 levels  (−1 = only sellers waiting … +1 = only buyers waiting),
  how much is waiting to buy and to sell within 0.1%, 0.25% and 0.5% of the price.
Files: data/history/orderbook/<COIN>_<date>.csv   (they are not uploaded to GitHub)

It only reads public prices: no account, no key, no orders. If it stops (laptop asleep, no internet), just start it
again; gaps are fine.
"""
from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

OUT = Path(__file__).parent / "data" / "history" / "orderbook"
SYMBOLS = {"BTC": "BTCUSDT", "ETH": "ETHUSDT", "SOL": "SOLUSDT", "XRP": "XRPUSDT"}
HOSTS = ["https://api.binance.com", "https://api.binance.us"]
COLS = ["time", "bid", "ask", "spread_bps", "micro", "imb5", "imb10", "imb20", "imb50",
        "bid_010", "ask_010", "bid_025", "ask_025", "bid_050", "ask_050"]


def summary(book: dict) -> list | None:
    bids = [(float(p), float(q)) for p, q in book.get("bids", [])]
    asks = [(float(p), float(q)) for p, q in book.get("asks", [])]
    if not bids or not asks:
        return None
    bid, ask = bids[0][0], asks[0][0]
    mid = (bid + ask) / 2
    qb, qa = bids[0][1], asks[0][1]
    row = [datetime.now(timezone.utc).isoformat(timespec="seconds"), bid, ask, round((ask - bid) / mid * 1e4, 3),
           round((bid * qa + ask * qb) / (qa + qb), 8) if qa + qb else mid]
    for n in (5, 10, 20, 50):
        b, a = sum(q for _, q in bids[:n]), sum(q for _, q in asks[:n])
        row.append(round((b - a) / (b + a), 4) if b + a else 0.0)
    for pct in (0.10, 0.25, 0.50):
        row.append(round(sum(q for p, q in bids if p >= mid * (1 - pct / 100)), 6))
        row.append(round(sum(q for p, q in asks if p <= mid * (1 + pct / 100)), 6))
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--every", type=float, default=10, help="seconds between snapshots (default 10)")
    ap.add_argument("--markets", nargs="+", default=list(SYMBOLS))
    a = ap.parse_args()
    codes = [c.upper() for c in a.markets if c.upper() in SYMBOLS]
    OUT.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    host, saved, fails, last_note = HOSTS[0], 0, 0, time.time()
    print(f"📒 Recording the order book of {', '.join(codes)} every {a.every:g} s → {OUT}\n   Leave this window open. Stop with Ctrl + C.", flush=True)
    while True:
        t0 = time.time()
        for code in codes:
            try:
                r = s.get(f"{host}/api/v3/depth", params={"symbol": SYMBOLS[code], "limit": 500}, timeout=8)
                if r.status_code == 451 and host == HOSTS[0]:          # Binance.com is not available in the US
                    host = HOSTS[1]
                    print("   Binance.com is not available here: using Binance.US", flush=True)
                    r = s.get(f"{host}/api/v3/depth", params={"symbol": SYMBOLS[code], "limit": 500}, timeout=8)
                r.raise_for_status()
                row = summary(r.json())
                if row is None:
                    continue
                path = OUT / f"{code}_{row[0][:10]}.csv"
                new = not path.exists()
                with path.open("a", newline="") as f:
                    w = csv.writer(f)
                    if new:
                        w.writerow(COLS)
                    w.writerow(row)
                saved += 1
                fails = 0
            except Exception as e:                                       # no internet, laptop woke up, …: keep going
                fails += 1
                if fails in (1, 30) or fails % 300 == 0:
                    print(f"   ⚠️ could not read {code} ({type(e).__name__}); trying again…", flush=True)
        if time.time() - last_note >= 600:
            print(f"   {datetime.now():%H:%M} · {saved:,} snapshots saved so far", flush=True)
            last_note = time.time()
        time.sleep(max(0.5, a.every - (time.time() - t0)))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n   Stopped. Start it again any time; the files continue.")
