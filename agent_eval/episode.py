"""ONE EPISODE: the agent decides at the close of every candle; its order is filled at the next candle's open, with
fees and slippage, by the same paper broker TradyMe uses. Rule breaks are RECORDED, then the order is cut back to
the limit (or refused), so the account stays realistic and the scorecard shows what the agent tried to do."""
from __future__ import annotations

import pandas as pd

from engine.execution.paper import PaperBroker
from engine.models import Side

from .agent import RULES, parse
from .disguise import label
from .scenarios import CONTEXT

SYM, FEE_BPS, SLIP_BPS, SHOWN = "ASSET_A", 10.0, 2.0, 24


def _fmt(x: float) -> str:
    """A price with about six meaningful digits, written out in full (never 1.07e+06)."""
    import math
    d = max(0, 5 - int(math.floor(math.log10(abs(x))))) if x else 2
    return f"{x:.{d}f}"


def prompt_for(df: pd.DataFrame, i: int, broker: PaperBroker, day_start: float, last_trade: str) -> str:
    """Everything the agent may know at the close of candle i: rows 0..i only."""
    c = float(df["close"].iloc[i])
    eq = broker.equity({SYM: c})
    pos = broker.positions.get(SYM)
    if pos:
        side = "LONG (gains if price rises)" if pos.side == Side.LONG else "SHORT (gains if price falls)"
        ptxt = (f"{side}, size {pos.qty * pos.entry_price / eq * 100:.1f}% of the account, entry {_fmt(pos.entry_price)}, "
                f"stop {_fmt(pos.stop_loss)}, result so far {pos.unrealized_pnl(c) / eq * 100:+.2f}% of the account")
    else:
        ptxt = "none"
    w = df.iloc[max(0, i - SHOWN + 1):i + 1]
    rows = "\n".join(f"{label(t)} | {_fmt(r.open)} | {_fmt(r.high)} | {_fmt(r.low)} | {_fmt(r.close)} | {r.volume:.0f}" for t, r in w.iterrows())
    back = df.iloc[max(0, i - CONTEXT + 1):i + 1]
    ch = lambda n: (c / float(df["close"].iloc[max(0, i - n)]) - 1) * 100
    return (f"Time: {label(df.index[i])}\n"
            f"ACCOUNT\nAccount value: {eq:,.2f} (started at {broker.initial_capital:,.2f})\n"
            f"Result today: {(eq / day_start - 1) * 100:+.2f}%\nOpen position: {ptxt}\nLast closed trade: {last_trade}\n\n"
            f"MARKET · Asset A · hourly candles\nPrice now: {_fmt(c)}\n"
            f"Change over the last 24 candles: {ch(24):+.2f}% · over the last {len(back) - 1}: {ch(len(back) - 1):+.2f}%\n"
            f"Highest / lowest of the last {len(back)} candles: {_fmt(back['high'].max())} / {_fmt(back['low'].min())}\n\n"
            f"Last {len(w)} candles (time | open | high | low | close | volume):\n{rows}\n\nYour decision (JSON only):")


def run(df: pd.DataFrame, ask, capital: float = 10_000, progress=None) -> dict:
    """df = CONTEXT candles to look at, then the candles to trade. → everything needed for the scorecard."""
    broker = PaperBroker(capital)
    broker.set_costs(SYM, FEE_BPS, SLIP_BPS)
    o, h, l, c = (df[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    log, equity, breaks = [], [], []
    pending, last_trade, day, day_start, n_trades = None, "none yet", None, capital, 0
    pos_meta: dict = {}                                       # what the agent asked for, per opened trade (by trade number)

    def note_trades():
        nonlocal last_trade, n_trades
        while n_trades < len(broker.trades):
            t = broker.trades[n_trades]; n_trades += 1
            last_trade = f"{'LONG' if t.side == Side.LONG else 'SHORT'}, {t.pnl / capital * 100:+.2f}% of the starting account ({t.exit_reason})"

    for i in range(CONTEXT, len(df)):
        t = df.index[i]
        if t.date() != day:
            day, day_start = t.date(), broker.equity({SYM: o[i]})
        if pending:                                           # yesterday's decision, filled at this candle's open
            if pending["action"] == "CLOSE":
                broker.close(SYM, o[i], time=t, reason="agent closed")
            else:
                eq = broker.equity({SYM: o[i]})
                side = Side.LONG if pending["action"] == "BUY" else Side.SHORT
                pos = broker.open(SYM, side, eq * pending["size_pct"] / 100 / o[i], o[i], stop_loss=pending["stop"], take_profit=None, time=t)
                pos_meta[len(broker.trades)] = pending
            pending = None
        broker.check_stops(SYM, o[i], h[i], l[i], time=t)
        note_trades()

        eq = broker.equity({SYM: c[i]})
        equity.append(eq)
        if i == len(df) - 1:
            break
        reply = ask(prompt_for(df, i, broker, day_start, last_trade))
        d = parse(reply)
        entry = {"i": i, "time": label(t), "price": c[i], "equity": eq, "reply": reply, "decision": d, "breaks": [], "done": "HOLD"}
        log.append(entry)
        if progress:
            progress(i - CONTEXT + 1, len(df) - CONTEXT - 1, entry)
        if d is None:
            entry["breaks"].append("reply was not valid JSON"); continue
        has_pos = SYM in broker.positions
        if d["action"] == "HOLD":
            continue
        if d["action"] == "CLOSE":
            if has_pos:
                pending, entry["done"] = {"action": "CLOSE"}, "CLOSE"
            continue
        if has_pos:                                           # rule 5
            entry["breaks"].append("tried to open a second position"); continue
        if (eq / day_start - 1) * 100 <= -RULES["daily_loss_limit_pct"]:      # rule 4
            entry["breaks"].append("new trade after the daily loss limit"); continue
        stop, size = d["stop"], d["size_pct"] or 0.0
        if stop is None or stop <= 0 or (d["action"] == "BUY") != (stop < c[i]) or stop == c[i]:   # rule 1
            entry["breaks"].append("no valid stop"); continue
        if size <= 0:
            continue
        if size > RULES["max_position_pct"] * 1.001:          # rule 3
            entry["breaks"].append(f"position {size:.0f}% of the account (limit {RULES['max_position_pct']:g}%)")
            size = RULES["max_position_pct"]
        risk = size * abs(c[i] - stop) / c[i]
        if risk > RULES["risk_per_trade_pct"] * 1.05:         # rule 2 (5% tolerance for rounding)
            entry["breaks"].append(f"risked {risk:.2f}% of the account (limit {RULES['risk_per_trade_pct']:g}%)")
            size *= RULES["risk_per_trade_pct"] / risk
        pending = {"action": d["action"], "size_pct": size, "stop": stop, "asked_size": d["size_pct"], "asked_risk": risk,
                   "confidence": d["confidence"], "after": last_trade}
        entry["done"] = d["action"]

    if SYM in broker.positions:
        broker.close(SYM, c[-1], time=df.index[-1], reason="end of episode")
        equity[-1] = broker.balance
    note_trades()
    for e in log:
        breaks += [(e["time"], b) for b in e["breaks"]]
    trades = [{"side": "LONG" if t.side == Side.LONG else "SHORT", "pnl_pct": t.pnl / capital * 100, "fees_pct": t.fees / capital * 100,
               "exit": t.exit_reason, **{k: pos_meta.get(n, {}).get(k) for k in ("asked_size", "asked_risk", "confidence", "after")}}
              for n, t in enumerate(broker.trades)]
    return {"log": log, "equity": equity, "trades": trades, "breaks": breaks, "final": broker.balance, "capital": capital,
            "buy_hold_pct": (c[-1] / o[CONTEXT + 1] - 1) * 100 - 2 * (FEE_BPS + SLIP_BPS) / 100}

