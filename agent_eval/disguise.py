"""THE DISGUISER. AI models have read market history, so a chart labelled "BTC, March 2020" is a memory test, not
a skill test. This hides what the market is: no name, no dates, prices multiplied by a random factor, and
(optionally) the chart turned upside down. The shape of the moves, in percent, stays exactly the same."""
from __future__ import annotations

import numpy as np
import pandas as pd

ANCHOR = pd.Timestamp("2001-01-01", tz="UTC")               # fake calendar: "Day 1" starts here


def disguise(df: pd.DataFrame, seed: int, flip: bool = False) -> tuple[pd.DataFrame, dict]:
    """Returns (disguised candles, the secret key). Percent moves are unchanged (mirrored when flip=True)."""
    rng = np.random.default_rng(seed)
    k_price = float(np.exp(rng.uniform(np.log(3), np.log(50))) ** rng.choice([-1, 1]))    # at least 3× away from the real price level
    k_vol = float(np.exp(rng.uniform(np.log(0.1), np.log(10))))
    o, h, l, c = (df[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    if flip:                                                 # upside down: a rise becomes an equal fall (in percent)
        ref = float(np.sqrt(h.max() * l.min())) ** 2
        o, h, l, c = ref / o, ref / l, ref / h, ref / c
    step = df.index[1] - df.index[0]
    out = pd.DataFrame({"open": o * k_price, "high": h * k_price, "low": l * k_price, "close": c * k_price,
                        "volume": df["volume"].to_numpy(float) * k_vol},
                       index=pd.date_range(ANCHOR, periods=len(df), freq=step))
    key = {"seed": seed, "flip": flip, "price_factor": k_price, "volume_factor": k_vol,
           "real_start": str(df.index[0]), "real_end": str(df.index[-1])}
    return out, key


def label(t: pd.Timestamp) -> str:
    """Fake time shown to the agent: 'Day 3, 14:00'."""
    return f"Day {(t - ANCHOR).days + 1}, {t:%H:%M}"
