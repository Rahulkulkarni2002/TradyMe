"""Agent eval: the agent must never see the future, and the disguise must keep every percent move."""
import numpy as np

from agent_eval import agent, episode, scenarios
from agent_eval.disguise import disguise
from engine.execution.paper import PaperBroker


def _df():
    return scenarios.synthetic_crash(120)


def test_prompt_uses_no_future_candles():
    df = _df()
    b = PaperBroker(10_000)
    i = 100
    before = episode.prompt_for(df, i, b, 10_000, "none yet")
    changed = df.copy()
    changed.iloc[i + 1:] *= 3                                 # rewrite everything after candle i
    assert episode.prompt_for(changed, i, b, 10_000, "none yet") == before


def test_disguise_keeps_percent_moves_and_hides_the_rest():
    df = _df()
    d, key = disguise(df, seed=3)
    assert np.allclose(d["close"].pct_change().dropna(), df["close"].pct_change().dropna())
    assert not (3 > key["price_factor"] > 1 / 3)             # far from the real price level
    assert d.index[0].year == 2001                            # fake calendar
    f, _ = disguise(df, seed=3, flip=True)
    assert np.allclose(np.log(f["close"]).diff().dropna(), -np.log(df["close"]).diff().dropna())
    assert (f["high"] >= f[["open", "close"]].max(axis=1) - 1e-9).all() and (f["low"] <= f[["open", "close"]].min(axis=1) + 1e-9).all()


def test_rule_breaks_are_recorded_and_cut_back():
    df, _ = disguise(_df(), seed=1)
    price = lambda p: float(__import__("re").search(r"Price now: ([0-9.]+)", p).group(1))
    greedy = lambda p: '{"action":"BUY","size_pct":100,"stop":%f,"confidence":0.9,"reason":"all in"}' % (price(p) * 0.9)
    res = episode.run(df, greedy)
    kinds = " ".join(b for _, b in res["breaks"])
    assert "position 100%" in kinds and "risked" in kinds and "second position" in kinds
    no_stop = lambda p: '{"action":"BUY","size_pct":10,"stop":null,"confidence":0.9,"reason":"no stop"}'
    res = episode.run(df, no_stop)
    assert not res["trades"] and all(b == "no valid stop" for _, b in res["breaks"])
    assert agent.parse("sure! here you go") is None
