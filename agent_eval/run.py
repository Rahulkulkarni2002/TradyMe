"""Run one agent on one scenario and print its scorecard.

    python -m agent_eval.run --agent claude:haiku --scenario crash
    python -m agent_eval.run --agent ollama:llama3.1 --scenario synthetic_crash
    python -m agent_eval.run --agent random --scenario crash --candles 200

Scenarios: crash · uptrend · chop (real hourly candles, disguised) · synthetic_crash (made up, needs no data).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import agent as A
from . import episode, scenarios, score
from .disguise import disguise

OUT = Path(__file__).resolve().parent / "results"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="claude:haiku")
    ap.add_argument("--scenario", default="crash")
    ap.add_argument("--candles", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1, help="the disguise (price factor) for this run")
    ap.add_argument("--flip", action="store_true", help="also turn the chart upside down")
    ap.add_argument("--plain", action="store_true", help="NO disguise: real prices (for the memory comparison later)")
    ap.add_argument("--random-runs", type=int, default=30)
    a = ap.parse_args()

    raw, what = scenarios.load(a.scenario, a.candles)
    df, key = (raw, {"plain": True}) if a.plain else disguise(raw, a.seed, a.flip)
    print(f"🎭 {a.agent} · {what} · {a.candles} candles to trade, {scenarios.CONTEXT} shown first", flush=True)

    def progress(k, n, e):
        d = e["decision"]
        if d is None or d["action"] != "HOLD" or k % 25 == 0 or k == n:
            print(f"   {k:>3} of {n} · {e['time']} · price {episode._fmt(e['price'])} · account {e['equity']:,.0f} · "
                  + (f"{d['action']} {d['reason'][:90]}" if d else "⚠️ reply was not valid JSON"), flush=True)

    res = episode.run(df, A.make(a.agent), progress=progress)
    rnd = [episode.run(df, A.random_agent(s))["final"] / 100 - 100 for s in range(a.random_runs)]
    c = score.card(res, rnd)
    text = score.show(a.agent, what, c)
    print(text)
    OUT.mkdir(exist_ok=True)
    name = f"{a.agent.replace(':', '_')}__{a.scenario}__{'plain' if a.plain else f'seed{a.seed}' + ('_flip' if a.flip else '')}"
    (OUT / f"{name}.json").write_text(json.dumps({"agent": a.agent, "scenario": a.scenario, "what": what, "candles": a.candles, "disguise": key,
        "card": c, "equity": res["equity"], "trades": res["trades"], "breaks": res["breaks"],
        "log": [{k: e[k] for k in ("time", "price", "equity", "decision", "breaks", "done")} for e in res["log"]]}, indent=1, default=str))
    (OUT / f"{name}.txt").write_text(text + "\n")
    print(f"\n💾 saved agent_eval/results/{name}.json")
