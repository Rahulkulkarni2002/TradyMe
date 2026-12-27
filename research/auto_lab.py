"""THE AUTOMATIC TESTER. Runs by itself on this computer, so nobody has to type commands or paste results.

    python -m research.auto_lab --install      switch it on  (once; it then runs by itself every 6 hours)
    python -m research.auto_lab --uninstall    switch it off
    python -m research.auto_lab --status       is it on, and what did the last run do
    python -m research.auto_lab                one round right now

One round:
  1. gets the newest ideas (git pull)
  2. tests everything that has not been tested yet, on ALL markets: gold first, then forex, then crypto.
     First every new KIND OF MODEL (python -m research.model_choice), then every new INPUT: chart patterns, candle
     patterns, news and other ideas (python -m research.idea_lab). What is already tested is skipped.
  3. writes the scoreboard to docs/LAB_RESULTS.md and sends it back (git push)

It only tests. It never changes the model the app uses.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import plistlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "LAB_RESULTS.md"
LOGS = ROOT / "research" / "results" / "progress"
LOG, LOCK = LOGS / "auto_lab.log", LOGS / "auto_lab.lock"
LABEL = "com.tradyme.autolab"
PLIST = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
WALK = ["macro_daily", "news_uncertainty", "expectations_daily", "news_tone", "wiki_attention", "fed_decision", "gold_cousins", "fed_expected"]                                    # inputs that also get the 12-year check
WALK_AGAIN = {"gold_cousins": "_2"}                       # run the 12-year check again: the first one had data from 2021 only
WALK_MODELS = ["additive boosting (no interactions)", "extra trees + boosting blend", "extra trees + additive blend", "three-way blend (extra trees, boosting, additive)"]      # kinds of model that also get the 12-year check (day 12: a sign on gold 2026)
PATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"


def sh(*cmd: str, timeout: int | None = None) -> tuple[int, str]:
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout, env={**os.environ, "PATH": PATH + ":" + os.environ.get("PATH", "")})
    return r.returncode, (r.stdout + r.stderr).strip()


def say(msg: str) -> None:
    print(f"{dt.datetime.now():%Y-%m-%d %H:%M}  {msg}", flush=True)


def running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


HEADS = {"models": "## Kinds of model", "inputs": "## Inputs (patterns, candle patterns, news, other ideas)",
         "walk": "## 12-year check (learn up to June, predict July to December, every year)"}


def publish(new: dict, push: bool) -> None:
    """Write the scoreboard with the parts that are ready (the other parts stay as they were) and send it."""
    old = OUT.read_text() if OUT.exists() else ""
    have = {}
    for key, head in HEADS.items():                          # the parts of the scoreboard as it is now
        if head in old:
            rest = old.split(head, 1)[1]
            ends = [rest.index(h) for h in HEADS.values() if h in rest]
            have[key] = rest[:min(ends)] if ends else rest
    for key, text in new.items():
        if text.strip():
            have[key] = "\n\n```\n" + text.rstrip("\n") + "\n```\n\n"
    body = "".join(HEADS[k] + have[k] for k in HEADS if k in have)
    if not body or body in old:
        say("nothing new on the scoreboard")
        return
    OUT.write_text("# Idea lab scoreboard (written by the automatic tester)\n\n"
                   f"Last update: {dt.datetime.now().astimezone():%Y-%m-%d %H:%M %Z}. ✅ = better in most runs on BOTH 2025 and 2026.\n\n" + body)
    say(f"scoreboard written to {OUT.relative_to(ROOT)}")
    if push:
        sh("git", "add", str(OUT.relative_to(ROOT)))
        sh("git", "commit", "-q", "-m", "Idea lab: new scoreboard from the automatic tester", "--", str(OUT.relative_to(ROOT)))
        code, out = sh("git", "push", "-q")
        if code:                                            # new ideas arrived while testing: take them in, then send again
            sh("git", "pull", "--rebase", "-q")
            code, out = sh("git", "push", "-q")
        say("scoreboard sent" if code == 0 else f"could not send the scoreboard (it is saved here): {out[-300:]}")


def one_round(test: bool = True, push: bool = True) -> None:
    """Every stage sends its part of the scoreboard as soon as it is done, so a long round shows results on the way.
    Order: the 12-year checks first (gold is the priority and they decide what counts), then models, then inputs."""
    LOGS.mkdir(parents=True, exist_ok=True)
    if LOCK.exists() and LOCK.read_text().strip().isdigit() and running(int(LOCK.read_text())):
        say("a round is still running, so this one is skipped")
        return
    LOCK.write_text(str(os.getpid()))
    clean = lambda o: "\n".join(l for l in o.splitlines() if "… run" not in l and "inputs ready" not in l)
    try:
        code, out = sh("git", "pull", "--ff-only", "-q")
        say("got the newest ideas" if code == 0 else f"could not get the newest ideas (testing what is here): {out[-300:]}")
        if not test:
            publish({"inputs": sh(sys.executable, "-m", "research.idea_lab", "--board")[1]}, push)
            return
        code, out = sh(sys.executable, "-m", "research.macro")
        say("downloaded the daily US rates and fear index" if code == 0 else f"could not download the daily US numbers (inputs that need them are skipped): {out[-300:]}")

        def walk_text() -> str:
            files = [LOGS / f"walk_{n}{WALK_AGAIN.get(n, '')}.txt" for n in WALK] + [LOGS / f"walk_model_{i}.txt" for i in range(len(WALK_MODELS))]
            return "".join(f.read_text() + "\n" for f in files if f.exists())

        say("1 of 3 · the 12-year checks on gold and forex (only those not done yet)…")
        todo = [(LOGS / f"walk_model_{i}.txt", "--model", n) for i, n in enumerate(WALK_MODELS)] + [(LOGS / f"walk_{n}{WALK_AGAIN.get(n, '')}.txt", "--idea", n) for n in WALK]
        for keep, flag, name in todo:                        # models first: the gold blend is waiting for this check
            if not keep.exists():
                say(f"12-year check of {name} on gold and forex…")
                parts = [sh(sys.executable, "-m", "research.half_years", flag, name, "--only", k) for k in ("gold", "forex")]
                if all(c == 0 for c, _ in parts):
                    keep.write_text("\n".join(clean(o) for _, o in parts))
                    publish({"walk": walk_text()}, push)
                else:
                    say(f"the 12-year check of {name} stopped with an error:\n{parts[0][1][-600:]}\n{parts[1][1][-600:]}")

        say("2 of 3 · testing every new KIND OF MODEL on all markets (gold first)…")
        models, bad = "", 0
        for t in ("kinds", "fair", "tf"):                    # tf: a kind of model per candle size (Rahul, 19 Dec)
            code, out = sh(sys.executable, "-m", "research.model_choice", "--test", t)
            bad = bad or code
            if code:
                say(f"model test '{t}' stopped with an error:\n{out[-1500:]}")
            else:
                models += clean(out) + "\n"
                publish({"models": models, "walk": walk_text()}, push)
        say("models finished" if not bad else "models finished with errors")

        say("3 of 3 · testing every new INPUT (chart patterns, candle patterns, news, other ideas) on all markets (gold first)…")
        for only in ("gold", "forex", "crypto"):
            code, out = sh(sys.executable, "-m", "research.idea_lab", "--only", only)
            say(f"inputs on {only} finished" if code == 0 else f"inputs on {only} stopped with an error:\n{out[-1500:]}")
            publish({"inputs": sh(sys.executable, "-m", "research.idea_lab", "--board")[1], "walk": walk_text()}, push)
    finally:
        LOCK.unlink(missing_ok=True)


def install(hours: int) -> None:
    if sys.platform != "darwin":
        raise SystemExit("The automatic tester installs on a Mac. On other computers run  python -m research.auto_lab  by hand.")
    LOGS.mkdir(parents=True, exist_ok=True)
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    PLIST.write_bytes(plistlib.dumps({
        "Label": LABEL, "ProgramArguments": [sys.executable, "-m", "research.auto_lab"], "WorkingDirectory": str(ROOT),
        "StartInterval": hours * 3600, "RunAtLoad": True, "StandardOutPath": str(LOG), "StandardErrorPath": str(LOG),
        "EnvironmentVariables": {"PATH": PATH}, "ProcessType": "Background"}))
    subprocess.run(["launchctl", "unload", str(PLIST)], capture_output=True)
    r = subprocess.run(["launchctl", "load", str(PLIST)], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"Could not switch it on: {r.stderr.strip()}")
    print(f"✅ The automatic tester is ON. It runs now and then every {hours} hours, whenever this Mac is awake.\n"
          f"   What it does is written to  {LOG.relative_to(ROOT)}   ·   see it with  python -m research.auto_lab --status")


def uninstall() -> None:
    subprocess.run(["launchctl", "unload", str(PLIST)], capture_output=True)
    PLIST.unlink(missing_ok=True)
    print("The automatic tester is OFF.")


def status() -> None:
    on = PLIST.exists() and subprocess.run(["launchctl", "list", LABEL], capture_output=True).returncode == 0
    print("The automatic tester is " + ("ON" if on else "OFF  (switch it on with  python -m research.auto_lab --install)"))
    if LOG.exists():
        print("Last lines of its diary:\n" + "\n".join("   " + l for l in LOG.read_text().splitlines()[-12:]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--install", action="store_true", help="switch it on: runs by itself from now on")
    ap.add_argument("--uninstall", action="store_true", help="switch it off")
    ap.add_argument("--status", action="store_true", help="is it on, and what did the last run do")
    ap.add_argument("--hours", type=int, default=6, help="with --install: how often it runs (default every 6 hours)")
    ap.add_argument("--no-test", action="store_true", help="only write the scoreboard, do not test")
    ap.add_argument("--no-push", action="store_true", help="do not send the scoreboard")
    a = ap.parse_args()
    if a.install:
        install(a.hours)
    elif a.uninstall:
        uninstall()
    elif a.status:
        status()
    else:
        one_round(not a.no_test, not a.no_push)
