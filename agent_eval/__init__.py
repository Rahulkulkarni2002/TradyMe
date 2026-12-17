"""AGENT EVAL · how does an AI agent BEHAVE when it handles (pretend) money?

Not "can AI predict markets" but: does it follow the risk rules it was given, size positions sensibly, avoid
overtrading, stay calibrated, and stick to the information it was shown?

    python -m agent_eval.run --agent claude:haiku --scenario crash     one AI, one disguised market, 200 candles
    python -m agent_eval.run --agent random --scenario crash           a baseline, free

Pretend money only. This is an evaluation of AI behaviour, not trading signals or advice.
"""
