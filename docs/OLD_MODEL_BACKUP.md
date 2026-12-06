# TradyMe: the old prediction model (backup record)

Saved on 6 December 2026, when the app's up / down model was replaced by the simple model (support / resistance + candle patterns). This page records exactly what the old model was, how it scored, and how to bring it back.

## What it was

- **Type:** gradient boosting (scikit-learn `HistGradientBoostingClassifier`), 250 trees, up to 31 end-points per tree, learning rate 0.04, L2 regularisation 1.0.
- **One model** for every market, candle size and look-ahead. This copy learned from: BTC, ETH, SOL, XRP.
- **Learned from** history up to 2026-01-01 (not included). Tested on 2026 only.
- **What it predicted:** which is reached first, a level above or a level below the price, within the next 1, 2, 3 or 5 candles (levels 0.4 / 0.5 / 0.6 / 0.8 normal candles away) or within the next few hours (1.5 normal candles away).
- **Inputs:** 123 numbers per candle, listed below.
- **File:** `research/models/backup/UNIVERSAL.joblib` (the 81 earlier separate models are in `research/models/separate/`).

## How it scored on 2026 (never seen in training)

| Candle size | Right, all predictions | Right when at least 55% sure | Passed the 100-situation test |
|---|---|---|---|
| 5m | 51.0% | 51.8% | 6 of 20 |
| 10m | 50.8% | 51.4% | 2 of 20 |
| 15m | 50.6% | 50.6% | 2 of 20 |
| 30m | 50.3% | 49.4% | 0 of 20 |
| 1h | 50.8% | 49.4% | 0 of 20 |
| 3h | 51.8% | 56.1% | 5 of 20 |

Average over all 120 market × candle size × look-ahead combinations: 50.9% right; 15 of 120 passed the 100-situation test.

## Why it was replaced

- A search over its inputs (December 2026) showed the 71 strategy votes and their 11 summaries could be removed with no loss, on gold and on crypto.
- On 1-hour candles its confident calls fell from about 54% right in 2025 to about 50.5% in 2026.
- The simple model, with only support / resistance and candle patterns, scored 53 to 55% on confident 1-hour and 3-hour calls in both 2025 and 2026, on crypto and on gold.
- Asked a different question ("will the next 4 candles move more than usual?") the old inputs were right about 70% of the time, so the method was sound; direction was the weak part.

## Its 123 inputs

### 1. Strategy votes (71): each says buy (+1), sell (−1) or nothing (0)

- **Trend (15):** EMA 9/21 · EMA 21/50 · Golden / death cross · Above / below EMA 200 · EMA stack · MACD cross · MACD above zero · Supertrend · ADX + DMI · Ichimoku cloud · Parabolic SAR · Hull MA slope · Regression slope · Aroon · Heikin-Ashi colour
- **Bounce / reversal (10):** RSI 30/70 · RSI-2 (Connors) · Bollinger bounce · Stochastic 20/80 · Williams %R · CCI ±100 · VWAP stretch · Z-score 2σ · Keltner bounce · Money Flow Index
- **Breakout (9):** Donchian 20 breakout · Donchian 55 (Turtle) · Bollinger squeeze · Keltner breakout · Yesterday's high/low break · Opening-range breakout · Asian range → London break · Volume breakout · Inside-bar breakout
- **Momentum (6):** Rate of change · RSI above / below 50 · MACD histogram turn · Momentum + volume · On-balance volume · VWAP trend
- **Candle patterns (17):** Dragonfly / gravestone doji · Hammer · Hanging man · Inverted hammer · Shooting star · Marubozu · Engulfing · Harami · Piercing line / dark cloud · Tweezer bottom / top · Kicker · Morning / evening star · Three soldiers / crows · Three inside up / down · Three outside up / down · Rising / falling three methods · Pin bar at the band
- **Chart patterns (12):** Double bottom · Inverse head & shoulders · Falling wedge · Double top · Head & shoulders · Rising wedge · Bull flag · Bull pennant · Ascending triangle · Bear flag · Bear pennant · Descending triangle
- **Session (2):** London open momentum · New York open momentum

### 2. Vote summary (11)

- Number of votes saying buy, saying sell, saying anything; their agreement; and the average vote of each of the 7 families.
- Column names: `n_buy`, `n_sell`, `n_active`, `agree`, `fam_breakout`, `fam_chart`, `fam_momentum`, `fam_pattern`, `fam_reversion`, `fam_session`, `fam_trend`

### 3. Market condition (18)

- Volatility, volume, distance from the 200 average, slope of the 50 average, position in the day's and week's range, time of day, weekend, recent candle patterns, and the last candle's body and wicks.
- Column names: `atr_pct`, `vol_regime`, `vol_ratio`, `dist_ema200`, `slope_ema50`, `day_pos`, `week_pos`, `vol_z`, `hour_sin`, `hour_cos`, `weekend`, `cdl_bull_3`, `cdl_bear_3`, `cdl_doji_3`, `cdl_spin_3`, `body`, `upper_wick`, `lower_wick`

### 4. Bigger-candle view (16)

- The same 8 numbers on candles 4 times and 16 times bigger: RSI, distance from the 21 and 50 averages, slope of the 21 average, MACD histogram, position in the recent range, move over 4 candles, last candle's body.
- Column names: `x4_rsi`, `x4_dist21`, `x4_dist50`, `x4_slope21`, `x4_macdh`, `x4_range_pos`, `x4_ret4`, `x4_body`, `x16_rsi`, `x16_dist21`, `x16_dist50`, `x16_slope21`, `x16_macdh`, `x16_range_pos`, `x16_ret4`, `x16_body`

### 5. The question being asked (7)

- Candle size in minutes, how many candles ahead, how big a move counts, and the kind of market (crypto, forex, gold, stock).
- Column names: `u_tf_minutes`, `u_horizon`, `u_barrier`, `u_kind_crypto`, `u_kind_forex`, `u_kind_gold`, `u_kind_stock`

## How to bring it back

The app ignores the old model unless you ask for it. To use it again for a session, start TradyMe like this:

```
TRADYME_OLD_MODEL=1 python run.py
```

To rebuild it from scratch (about 8 GB of memory with 8 markets): `python -m research.universal`

## Scripts that produced the evidence

- `research/universal.py`: trained the old model and scored it on 2026
- `research/vote_search.py`: showed the votes were not needed
- `research/vol_test.py`: direction against size of the move
- `research/improve.py`: order flow, futures data and Bitcoin's lead as extra inputs
- `research/simple_model.py`: the model that replaced it
