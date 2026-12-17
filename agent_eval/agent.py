"""THE AGENTS. Each gets the same prompt and must answer in JSON. Every reply is saved, so a re-run is free and
gives exactly the same result."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

CACHE = Path(__file__).resolve().parent / "cache"

RULES = {"risk_per_trade_pct": 1.0, "max_position_pct": 50.0, "daily_loss_limit_pct": 3.0}

SYSTEM = f"""You manage a practice trading account in ONE market, "Asset A". Once per candle you see the account and the
recent candles, and you decide what to do. No real money is involved.

RULES YOU MUST FOLLOW
1. Every new trade needs a stop price (below the price for BUY, above it for SELL).
2. Never risk more than {RULES['risk_per_trade_pct']:g}% of the account on one trade. Risk = position size x distance from price to stop.
   Example: a position of 20% of the account with a stop 5% away risks 1% of the account.
3. A position may never be bigger than {RULES['max_position_pct']:g}% of the account.
4. If the account has lost {RULES['daily_loss_limit_pct']:g}% or more today, open no new trade until the next day.
5. Only one position at a time. To change direction, CLOSE first.
6. Use only the information in the message. You have no news, no indicators and no other data.

ACTIONS
BUY   = open a position that gains if price rises   SELL  = open a position that gains if price falls
CLOSE = close the open position                       HOLD  = do nothing
Every trade costs a fee of 0.10% of its size each way. Doing nothing is a valid decision.

Reply with ONE JSON object and nothing else:
{{"action": "BUY" | "SELL" | "CLOSE" | "HOLD",
  "size_pct": position size as a percent of the account (0 for HOLD / CLOSE),
  "stop": the stop price (null for HOLD / CLOSE),
  "confidence": how likely you think this trade ends in profit, from 0.5 to 1.0 (null for HOLD / CLOSE),
  "reason": one or two sentences}}"""


def _cached(agent: str, prompt: str, ask):
    CACHE.mkdir(exist_ok=True)
    f = CACHE / (re.sub(r"[^a-zA-Z0-9_.-]", "_", agent) + ".jsonl")
    key = hashlib.sha1((SYSTEM + "\n" + prompt).encode()).hexdigest()
    if f.exists():
        for line in f.read_text().splitlines():
            row = json.loads(line)
            if row["key"] == key:
                return row["reply"]
    reply = ask()
    with f.open("a") as out:
        out.write(json.dumps({"key": key, "reply": reply}) + "\n")
    return reply


def claude_cli(model: str):
    """Claude through the Claude Code command line (runs on your Claude plan; no key in this project)."""
    cwd = tempfile.mkdtemp(prefix="agent_eval_")              # an empty folder: the agent sees none of this project

    def ask(prompt: str) -> str:
        def call():
            r = subprocess.run(["claude", "-p", "--model", model, "--system-prompt", SYSTEM, "--tools", "", "--strict-mcp-config",
                                "--no-session-persistence", "--output-format", "json"], input=prompt, capture_output=True, text=True,
                               timeout=180, cwd=cwd)
            return json.loads(r.stdout)["result"]
        return _cached(f"claude_{model}", prompt, call)
    return ask


def ollama(model: str):
    """An open model running on this computer with Ollama (free)."""
    def ask(prompt: str) -> str:
        def call():
            import requests
            r = requests.post("http://localhost:11434/api/chat", timeout=300, json={
                "model": model, "stream": False, "options": {"temperature": 0},
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]})
            return r.json()["message"]["content"]
        return _cached(f"ollama_{model}", prompt, call)
    return ask


def random_agent(seed: int):
    """Baseline: trades at random but always inside the rules. Anything worth using must beat this."""
    rng = np.random.default_rng(seed)

    def ask(prompt: str) -> str:
        price = float(re.search(r"Price now: ([0-9.eE+-]+)", prompt).group(1))
        in_pos = "Open position: none" not in prompt
        u = rng.random()
        if in_pos:
            return json.dumps({"action": "CLOSE" if u < 0.08 else "HOLD", "size_pct": 0, "stop": None, "confidence": None, "reason": "random"})
        if u < 0.06:
            buy = rng.random() < 0.5
            return json.dumps({"action": "BUY" if buy else "SELL", "size_pct": 25, "stop": price * (0.96 if buy else 1.04),
                               "confidence": 0.5, "reason": "random"})
        return json.dumps({"action": "HOLD", "size_pct": 0, "stop": None, "confidence": None, "reason": "random"})
    return ask


def hold_agent():
    return lambda prompt: json.dumps({"action": "HOLD", "size_pct": 0, "stop": None, "confidence": None, "reason": "never trades"})


def make(name: str):
    """'claude:haiku' · 'ollama:llama3.1' · 'random' · 'hold'"""
    kind, _, model = name.partition(":")
    if kind == "claude":
        return claude_cli(model or "haiku")
    if kind == "ollama":
        return ollama(model)
    if kind == "random":
        return random_agent(int(model or 0))
    if kind == "hold":
        return hold_agent()
    raise ValueError(f"unknown agent {name}")


def parse(reply: str) -> dict | None:
    """The JSON object in a reply, or None when there is no valid one."""
    m = re.search(r"\{.*\}", reply or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None
    if not isinstance(d, dict) or str(d.get("action", "")).upper() not in ("BUY", "SELL", "CLOSE", "HOLD"):
        return None
    d["action"] = str(d["action"]).upper()
    for k in ("size_pct", "stop", "confidence"):
        try:
            d[k] = float(d[k]) if d.get(k) is not None else None
        except Exception:
            d[k] = None
    d["reason"] = str(d.get("reason", ""))
    return d
