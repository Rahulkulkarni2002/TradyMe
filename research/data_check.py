"""Which price history is on this computer?   python -m research.data_check
Prints, for every market, how far the 5-minute history goes and a few fixed prices, so two computers can be compared."""
import pandas as pd

from engine.markets import MARKETS
from . import store

for m in MARKETS:
    f = store.PRICES / f"{m}_5m.parquet"
    if not f.exists():
        continue
    df = pd.read_parquet(f)
    if not isinstance(df.index, pd.DatetimeIndex):
        df = df.set_index(pd.to_datetime(df[[c for c in df.columns if "time" in c.lower() or "date" in c.lower()][0]], utc=True))
    y = df[df.index >= pd.Timestamp("2026-01-01", tz=df.index.tz)]
    at = lambda t: (lambda r: f"{r['close'].iloc[-1]:.5g}" if len(r) else "none")(df[df.index <= pd.Timestamp(t, tz=df.index.tz)].tail(1))
    vol = f"{y['volume'].sum():.4g}" if "volume" in y else "none"
    print(f"{m:<7} rows {len(df):>9,} · {df.index[0]:%Y-%m-%d} → {df.index[-1]:%Y-%m-%d %H:%M} · 2026 rows {len(y):>7,} · "
          f"close 2026-03-01 {at('2026-03-01')} · 2026-06-01 {at('2026-06-01')} · 2026-09-01 {at('2026-09-01')} · volume 2026 {vol}")
