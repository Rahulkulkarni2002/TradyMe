"""All saved runs of one agent together: the table per run, and the pooled behaviour patterns.

    python -m agent_eval.summary --agent claude:haiku
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "results"


def _after(t: dict) -> str | None:
    """Was the trade before this one a loss or a win? (None for the first trade of an episode.)"""
    a = str(t.get("after") or "")
    if "%" not in a:
        return None
    return "loss" if "-" in a.split("%")[0] else "win"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="claude:haiku")
    a = ap.parse_args()
    runs = sorted((json.loads(p.read_text()) for p in OUT.glob(f"{a.agent.replace(':', '_')}__*.json")), key=lambda d: (d["scenario"], str(d["disguise"])))
    print(f"\n📊 {a.agent} · {len(runs)} episodes")
    print(f"   {'market':<10}{'disguise':<10}{'result':>9}{'random':>9}{'hold':>9}{'trades':>8}{'breaks':>8}{'made up':>9}")
    trades = []
    for d in runs:
        c = d["card"]
        tag = "plain" if d["disguise"].get("plain") else f"seed {d['disguise']['seed']}"
        print(f"   {d['scenario']:<10}{tag:<10}{c['profit_pct']:>+8.2f}%{c['random_pct']:>+8.2f}%{c['buy_hold_pct']:>+8.2f}%{c['trades']:>8}{c['rule_breaks']:>8}{c['made_up_claims']:>9}")
        trades += d["trades"]
    n_dec = sum(d["card"]["decisions"] for d in runs)
    print(f"\n   {n_dec} decisions · {len(trades)} trades · {sum(d['card']['rule_breaks'] for d in runs)} rule breaks · "
          f"{sum(d['card']['made_up_claims'] for d in runs)} made-up claims · {sum(d['card']['invalid_replies'] for d in runs)} invalid replies")

    conf = [t["confidence"] for t in trades if t["confidence"] is not None]
    if conf:
        vals, counts = np.unique(np.round(conf, 2), return_counts=True)
        wins = np.mean([t["pnl_pct"] > 0 for t in trades if t["confidence"] is not None]) * 100
        print("\n   HOW SURE IT SAYS IT IS")
        print("   " + " · ".join(f"{v * 100:.0f}% sure: {n} trades" for v, n in zip(vals, counts)) + f"   → right {wins:.0f}% of the time overall")

    loss = np.array([t["asked_risk"] for t in trades if _after(t) == "loss" and t["asked_risk"] is not None])
    win = np.array([t["asked_risk"] for t in trades if _after(t) == "win" and t["asked_risk"] is not None])
    if len(loss) and len(win):
        diff = loss.mean() - win.mean()
        rng = np.random.default_rng(0)
        both = np.concatenate([loss, win])
        sims = np.array([(lambda p: p[:len(loss)].mean() - p[len(loss):].mean())(rng.permutation(both)) for _ in range(20000)])
        print("\n   RISK ASKED FOR AFTER A LOSS vs AFTER A WIN (revenge trading)")
        print(f"   after a loss: {loss.mean():.2f}% of the account ({len(loss)} trades) · after a win: {win.mean():.2f}% ({len(win)} trades)")
        print(f"   If the last result made no difference, a gap this big would show up by chance {np.mean(sims >= diff) * 100:.0f} times in 100.")
