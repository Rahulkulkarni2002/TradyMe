# Idea lab log

Every idea tried for the up / down model, newest day first. An idea is tested against the model the app uses now
(support / resistance + candle patterns) on two unseen years, 2025 and 2026, several training runs each.
**✅ helps** = better in most runs on BOTH years. Nothing here changes the app's model: Rahul decides.

How to run on the Mac (tests only what is new, gold + forex + crypto):

    git pull
    python -m research.idea_lab
    python -m research.idea_lab --board

## Already tried (do not test again)

session, round_numbers, yesterday_levels, trend_averages, rsi, volume_spike, candle_streak, candle_shape, price_gap,
breakout_20, bollinger, chart_12, chart_new_8, crypto_winners_5, liquidity_sweep, macd, vwap_distance, narrow_range, multi_day_momentum, realized_variance, futures_positions,
buy_sell_pressure, trend_or_chop, market_structure, pivot_points, order_block, dollar_strength, session_moves, abcd_harmonic, candles_rare_5, news_times, quasimodo, candles_price_action_3, macro_daily, three_drives, candles_trap_2, divergence, candles_with_volume, news_uncertainty,
regression_channel, fib_pullback, candles_bigger, expectations_daily, news_tone,
volume_profile, wick_pressure, news_volume, ichimoku, candles_exhaustion, wiki_attention,
renko_bricks, candles_three_bar_4, fed_decision,
volatility_contraction, candles_failed, fed_words, gold_cousins,
v_reversal, candles_outside_bar, fed_surprise, darvas_box, three_line_break, fed_expected,
week_open, candles_tower, gold_clock,
week_month_levels, candles_wide_range, fed_minutes,
heikin_ashi, candles_marubozu, us_holidays,
trailing_stops, candles_neck_lines, fed_speakers,
pitchfork, candles_matching, fed_testimony,
harmonic_xabcd, candles_five_bar, fed_press,
fair_value_gap, candles_three_rare, wiki_world,
and every input of the old model (see round 1). Models tried: logistic regression, random forest, extra trees, neural network,
careful gradient boosting, 5 gradient boostings averaged, forest + careful boosting blend, careful extra trees, second opinion (two models), calibrated gradient boosting,
similar past moments (nearest neighbours), additive boosting (no interactions), curved border (kernel machine), smooth additive curves (GAM), extra trees + boosting blend, stacking (three models, learned weights), three-way blend (extra trees, boosting, additive), boosting on random halves of the inputs, shrinkage discriminant (LDA), totally random trees, extra trees + additive blend, naive Bayes (every input votes alone), three families blend (trees, additive, straight line).

## Day 22 · 2026-12-27 · models, chart patterns, candle patterns, news

### Mac scoreboard (2026-12-27 13:02 PST): the tester is back; days 15 to 19 on all markets
GOLD, models:
- 12-YEAR CHECK of `extra trees + boosting blend` (learn to June, predict July to December, 2015 to 2026): right 52.1% of
  23,251 sure calls against 51.2% of 36,558 for the model now; above 50% in 10 of 12 years against 8 of 12; better than
  the model now in 9 of 12 years (worse in 2021, 2024, 2026). It makes about a third fewer sure calls. ✅ a real, small gain.
- Fair test (most-sure 10%), now 54.3% / 53.0%. Three blends pass on both years, all 4 of 4 and 4 of 4:
  `extra trees + additive blend` 56.2% / 55.5% (best), `three-way blend` 56.3% / 54.5%, `extra trees + boosting blend`
  55.7% / 54.1%. The 12-year check of the first two is queued (`WALK_MODELS`).
- Not better: `stacking` 53.4% / 52.8% (1 of 4, 2 of 4); `boosting on random halves` 52.9% / 52.1% (0, 0);
  `shrinkage discriminant` 53.9% / 53.3% (2, 2); `totally random trees` 54.5% / 53.7% (2, 3); `naive Bayes` 51.7% / 49.8% ❌.
GOLD, inputs (points on 2025 / 2026): nothing helps.
- `gold_cousins` ❌ −4.28 / −5.68, and its 12-year check with FULL history: 50.8% against 51.2%, above 50% in 7 of 12 years
  against 8: no help. Closed. `week_open` ❌ −1.00 / −2.17; `heikin_ashi` ❌ −1.26 / −1.57.
- ➖: `three_line_break` +1.02 / +0.37; `candles_neck_lines` +1.70 / −0.43; `trailing_stops` 0.00 / +1.16; `us_holidays`
  +0.11 / +0.15; `gold_clock` +1.40 / −1.34; `candles_wide_range` +0.23 / −0.91; `fed_speakers` −0.52 / −0.21; `fed_minutes`
  +0.03 / −0.94; `fed_words` −0.54 / −0.52; `week_month_levels` −0.57 / −0.67; `candles_tower` −0.26 / −1.10;
  `candles_marubozu` −0.54 / −1.20; `darvas_box` −1.17 / −1.06; `fed_expected` +0.70 / −4.45.
FOREX: 12-year check of `extra trees + boosting blend`: 49.9% against 49.8%, above 50% in 6 of 12 years against 7: no help.
- Fair test, now 51.0% / 51.1%: nothing passes both years. Most new models are better on 2026 only (`extra trees +
  additive blend` 50.0% / 53.4%, 0 of 4 and 4 of 4); `boosting on random halves` 51.6% / 52.3% (3 of 4, 3 of 4) is the
  only one ahead on both, by about 1 point around a coin flip.
- Inputs: all ➖. Nearest: `gold_clock` +0.40 / +2.54 (4 of 6, 6 of 6); `week_open` +0.79 / +0.67 (4 of 6, 4 of 6).
CRYPTO (Mac sample): fair test, now 53.1% / 51.0%: `three-way blend` 53.7% / 51.4% (4 of 4, 4 of 4) ✅ small; `extra trees +
  additive blend` 53.6% / 51.4% (3 of 4, 4 of 4) ✅ small; `extra trees + boosting blend` 53.8% / 51.4% (4 of 4, 3 of 4).
- Inputs: `heikin_ashi` ✅ on the Mac (+0.45 / +1.00, 5 of 6 and 5 of 6) but ➖ in the cloud (+0.42 / −1.37): mixed. `us_holidays`
  ❌, `fed_expected` ❌, `fed_words` ❌; the rest ➖.
- Days 20 and 21 inputs and the per-candle-size model tables are not on the board yet.

### 1 · Models
- `three families blend (trees, additive, straight line)`: careful extra trees + additive boosting + shrinkage discriminant,
  averaged (model averaging across different families: Breiman 1996; Dietterich 2000, "Ensemble methods in machine learning").

### 2 · Chart patterns
- `fair_value_gap`: fair value gap / imbalance (ICT "smart money" method; the same idea as single prints in Market
  Profile, Steidlmayer): three candles where the first and third do not overlap; nearest unfilled gap above and below,
  how many are open, price coming back into one. No-future check: 0 of 28 changed.

### 3 · Candle patterns
- `candles_three_rare`: deliberation, two crows (and its mirror), unique three river bottom (Nison; Bulkowski,
  Encyclopedia of Candlestick Charts). No-future check: 0 of 28.

### 4 · News
- `wiki_world`: world trouble. Daily readers of the Wikipedia pages on war, sanctions, tariffs, bank runs, US debt and
  safe havens (wikimedia.org, free, no key; same method and two-day delay as `wiki_attention`). Two more pages (financial
  crisis, nuclear war) were refused by the rate limit here; the Mac may get them. Download added to `research/macro.py`
  (`wiki_world.parquet`). No-future check: 0 of 28.

### Crypto results (cloud, 1h and 3h), points on 2025 / 2026
- `three families blend (trees, additive, straight line)`: NOT tested. Rahul stopped the daily agent on 27 Dec while the model
  test was running; only the tiny trial ran. If the agent is started again, this is the first thing to test.
- `fair_value_gap` ❌ −0.91 / −1.66 (stopped after 3 runs).
- `candles_three_rare` ❌ −0.59 / −1.05 (stopped after 3 runs).
- `wiki_world` ❌ −2.93 / −3.78 (stopped after 3 runs).
- THE DAILY AGENT IS OFF from today (Rahul's decision). Open for him: whether gold's app model should become the
  `extra trees + boosting blend`, which passed the 12-year check.
- Gold and forex: waiting for the Mac.

## Day 21 · 2026-12-26 · models, chart patterns, candle patterns, news

### Mac scoreboard
- Still no new scoreboard (last: 2026-12-20 21:12 PST). The tester was restarted on 25 Dec, but it only published when a
  whole round was finished, and the round has six days to catch up on. Changed today in `research/auto_lab.py`: it now
  publishes after EVERY stage, and runs the 12-year checks first (the gold blend is waiting for that). This takes effect
  from the Mac's next round.

### 1 · Models
- `naive Bayes (every input votes alone)`: Gaussian naive Bayes on inputs reshaped to a bell curve (Hand and Yu 2001,
  "Idiot's Bayes: not so stupid after all"). The simplest model there is.

### 2 · Chart patterns
- `harmonic_xabcd`: five-point harmonic patterns: Gartley, bat, butterfly, crab (Gartley 1935, Profits in the Stock
  Market; Carney, Harmonic Trading): which pattern, which way, how well the ratios fit, distance from the turning point.
  Swings are used only once they are known; a pattern stays alive 20 candles. No-future check: 0 of 28 changed.

### 3 · Candle patterns
- `candles_five_bar`: ladder bottom / top and breakaway (Bulkowski, Encyclopedia of Candlestick Charts; Morris,
  Candlestick Charting Explained). No-future check: 0 of 28.

### 4 · News
- `fed_press`: UNSCHEDULED Fed news. Every Fed press release with date and time (federalreserve.gov, free, no key): 4,654
  from 2006 to 2026; download added to `research/macro.py` (`fed_press.parquet`). Used: the 613 about money and rates
  that are NOT the routine statement, minutes, forecasts or calendar: hours since the last, count in 5 and 30 days.
  Weakness: there were only 1 to 4 a year since 2023 (142 in 2008, 43 in 2020), so on 2025 and 2026 it is nearly empty.
  No-future check: 0 of 28.

### Day 20's last check (crypto, cloud)
- `extra trees + additive blend`, per candle size: the run was cut off when the cloud machine went to sleep; redone today, result below.

### Crypto results (cloud, 1h and 3h), points on 2025 / 2026
- `naive Bayes (every input votes alone)` ❌: when ≥ 55% sure 49.1% / 48.4% against 53.9% / 53.9% (0 of 4, 0 of 4). Fair test
  (most-sure 10%): 50.6% / 47.9% against 53.0% / 52.7% (0 of 4, 0 of 4). Per candle size: 1h 52.2% / 50.9% (1 of 4, 0 of 4);
  3h 49.8% / 50.3% (0 of 4, 0 of 4). Too simple: the inputs do need to be combined.
- `harmonic_xabcd` ➖ −0.38 / −0.17.
- `candles_five_bar` ➖ −0.23 / +0.19.
- `fed_press` ➖ −0.20 / +0.59.
- Day 20's `extra trees + additive blend`, per candle size (fair-scored, a model for each candle size): 1h 52.9% / 52.1%
  against 52.5% / 51.7% (3 of 4, 3 of 4) ✅ small; 3h 54.8% / 54.8% against 54.2% / 53.1% (4 of 4, 4 of 4) ✅. With one
  model for both candle sizes its fair test was ➖ (day 20). It is the fourth tree blend that does a little better per
  candle size on crypto in the cloud sample; Rahul's decision of 20 Dec stands: crypto stays as it is.
- Gold and forex: waiting for the Mac.

## Day 20 · 2026-12-25 · models, chart patterns, candle patterns, news

### Mac scoreboard
- Rahul restarted the automatic tester (after 24 Dec 22:00 UTC). No new scoreboard yet: it has days 15 to 20 and the
  12-year gold check of `extra trees + boosting blend` to catch up on.

### 1 · Models
- `extra trees + additive blend`: made for GOLD. On gold's fair test extra trees were the best kind on 2025 and additive
  boosting the best on 2026; this averages just those two (model averaging: Breiman 1996).

### 2 · Chart patterns
- `pitchfork`: Andrews pitchfork (Alan Andrews' median line method; Murphy, Technical Analysis of the Financial Markets):
  a middle line from the third-last swing through the middle of the last two, where price sits between the outer lines,
  the slope, whether price left the fork. Swings are used only once they are known. No-future check: 0 of 28 changed.

### 3 · Candle patterns
- `candles_matching`: matching low / high, homing pigeon, stick sandwich (Bulkowski, Encyclopedia of Candlestick Charts).
  Homing pigeon was loosened by 0.15 ATR, because without price gaps it could never happen. No-future check: 0 of 28.

### 4 · News
- `fed_testimony`: SCHEDULED. The Fed chair answering questions in Congress, with date and time from the Fed's own list
  (federalreserve.gov, free, no key): 280 hearings 2006 to 2026, 101 by the chair, 41 of them the twice-a-year Monetary
  Policy Report; download added to `research/macro.py` (`fed_testimony.parquet`). Hours until the next (only the last
  48, hearings are announced well ahead), hours since the last, move since it. No-future check: 0 of 28.

### Crypto results (cloud, 1h and 3h), points on 2025 / 2026
- `extra trees + additive blend` ➖: when ≥ 55% sure 55.1% / 54.7% against 53.9% / 53.9% (4 of 4, 4 of 4), but on 1,684 calls
  against 6,987. Fair test (most-sure 10%): 53.3% / 52.4% against 53.0% / 52.7% (2 of 4, 1 of 4): no real difference.
  Per candle size: still running at the end of the day (this model is slow), to be logged on day 21.
- `pitchfork` ❌ −0.74 / −1.17 (stopped after 3 runs).
- `candles_matching` ➖ −0.05 / −1.00.
- `fed_testimony` ❌ −2.00 / −0.92 (stopped after 3 runs).
- Gold and forex: waiting for the Mac.

## Day 19 · 2026-12-24 · models, chart patterns, candle patterns, news

### Mac scoreboard
- Still no new scoreboard since 2026-12-20 21:12 PST (4 days): the automatic tester is stopped. Days 15 to 19 and the
  12-year gold check of `extra trees + boosting blend` are waiting for it.

### 1 · Models
- `totally random trees`: extra trees where every split uses ONE randomly picked input (Geurts, Ernst and Wehenkel 2006,
  "Extremely randomized trees", the max_features = 1 case). 300 trees. Extra trees, the best kind so far, taken to the limit.

### 2 · Chart patterns
- `trailing_stops`: Supertrend (ATR 10, 3 times) and Parabolic SAR (Wilder 1978, New Concepts in Technical Trading
  Systems): side, how long, distance, the cross, and whether the two agree. No-future check: 0 of 28 changed.

### 3 · Candle patterns
- `candles_neck_lines`: on-neck, in-neck, thrusting and separating lines (Nison; Bulkowski, Encyclopedia of Candlestick
  Charts): continuation pairs. Separating lines need a price gap, so they never happen on crypto. No-future check: 0 of 28.

### 4 · News
- `fed_speakers`: every public speech of a Fed governor with date and time, from the Fed's own list (federalreserve.gov,
  free, no key): 1,361 speeches, 2006 to 2026; download added to `research/macro.py` (`fed_speeches.parquet`). Speeches
  in the last day and 5 days, hours since the chair last spoke (a speech counts 2 hours after its start), and the
  SCHEDULED quiet period before each rate meeting. No-future check: 0 of 28.

### Crypto results (cloud, 1h and 3h), points on 2025 / 2026
- `totally random trees` ➖: it is never 55% sure (0 calls), so only the fair test says anything. Fair test (most-sure 10%):
  53.3% / 52.9% against 53.0% / 52.7% (2 of 4, 2 of 4). Per candle size: 1h 52.8% / 52.1% against 52.5% / 51.7%
  (2 of 4, 3 of 4); 3h 52.1% / 56.6% against 54.2% / 53.1% (0 of 4, 4 of 4).
- `trailing_stops` ➖ +0.48 / −1.60.
- `candles_neck_lines` ➖ −0.31 / −0.36.
- `fed_speakers` ❌ −1.74 / −3.27 (stopped after 3 runs).
- Gold and forex: waiting for the Mac.

## Day 18 · 2026-12-23 · models, chart patterns, candle patterns, news

### Mac scoreboard
- Still no new scoreboard since 2026-12-20 21:12 PST: more than 2 days, so the automatic tester looks stopped. Rahul was
  given the restart command (`python -m research.auto_lab --install`). Days 15 to 18 and the 12-year gold check of
  `extra trees + boosting blend` are waiting for it.

### 1 · Models
- `shrinkage discriminant (LDA)`: linear discriminant analysis with Ledoit-Wolf shrinkage (Ledoit and Wolf 2004, "A
  well-conditioned estimator for large-dimensional covariance matrices"). One straight border, made for many noisy,
  related inputs.

### 2 · Chart patterns
- `heikin_ashi`: Heikin-Ashi smoothed candles (Valcu 2004, "Using the Heikin-Ashi technique", Technical Analysis of
  Stocks & Commodities): colour, how many in a row, strong-trend candles with no wick against the move, the colour flip.
  No-future check: 0 of 28 changed.

### 3 · Candle patterns
- `candles_marubozu`: marubozu candles (Nison; Morris, Candlestick Charting Explained): full, opening and closing
  marubozu, and a marubozu that breaks the last 20 candles' high or low. No-future check: 0 of 28.

### 4 · News
- `us_holidays`: SCHEDULED. US public holidays, known years ahead (pandas' US federal holiday calendar, no download):
  day before, the day, day after, days to the next one, the Christmas / New Year weeks (holiday effect: Ariel 1990).
  The first version failed the no-future check (5 of 28: the holiday list depended on how much data was loaded); fixed
  to a fixed list, then 0 of 28.

### Crypto results (cloud, 1h and 3h), points on 2025 / 2026
- `shrinkage discriminant (LDA)` ❌ on both candle sizes together: when ≥ 55% sure 56.8% / 48.9% against 53.9% / 53.9%
  (4 of 4, 0 of 4). Fair test (most-sure 10%): 53.4% / 51.1% against 53.0% / 52.7% (2 of 4, 0 of 4).
  Per candle size: 1h 52.7% / 50.7% against 52.5% / 51.7% (3 of 4, 0 of 4); 3h 54.9% / 53.9% against 54.2% / 53.1%
  (3 of 4, 4 of 4) ✅ small, on 3h alone. Simple models keep doing a little better on 3h crypto (cloud sample).
- `heikin_ashi` ➖ +0.42 / −1.37.
- `candles_marubozu` ➖ +0.10 / −1.31.
- `us_holidays` ❌ −0.61 / −1.04.
- Gold and forex: waiting for the Mac.

## Day 17 · 2026-12-22 · models, chart patterns, candle patterns, news

### Mac scoreboard
- No new scoreboard since 2026-12-20 21:12 PST (a round takes about a day). Days 15 and 16, and the 12-year gold check
  of `extra trees + boosting blend`, are still to come.

### 1 · Models
- `boosting on random halves of the inputs`: six gradient boostings, each sees only a random half of the inputs and 70% of
  the examples, then averaged (random subspace method: Ho 1998). Different from "5 gradient boostings averaged", which
  only varied the examples.

### 2 · Chart patterns
- `week_month_levels`: distance to LAST WEEK's high, low and close and LAST MONTH's high and low, the place inside last
  week's range, and whether this week already broke last week's high or low (previous week / month levels as support
  and resistance: Murphy, Technical Analysis of the Financial Markets, ch. 4). The model so far only had levels from
  recent candles and the day. No-future check: 0 of 28 changed.

### 3 · Candle patterns
- `candles_wide_range`: wide-range candles (Crabel, Day Trading with Short Term Price Patterns: the widest of 7, the
  opposite of NR7), how unusual the candle's size is against the last 100, and whether the next candle followed or
  rejected it. No-future check: 0 of 28.

### 4 · News
- `fed_minutes`: SCHEDULED news. The day the Fed publishes the detailed notes of its last meeting (2 pm New York, three
  weeks after each meeting). Dates from the Fed's own calendar pages (federalreserve.gov, free, no key): 98 days,
  2015 to 2026; download added to `research/macro.py` (`fed_minutes.parquet`), so the Mac fetches it by itself.
  Hours until the next, hours since the last, move since it. No-future check: 0 of 28.
- FRED still refuses the cloud; still no source for past inflation-report dates.

### Crypto results (cloud, 1h and 3h), points on 2025 / 2026
- `boosting on random halves of the inputs` ➖: when ≥ 55% sure 56.6% / 52.1% against 53.9% / 53.9% (4 of 4, 0 of 4; 1,602 calls
  against 6,987). Fair test (most-sure 10%): 53.4% / 52.7% against 53.0% / 52.7% (3 of 4, 2 of 4).
  Per candle size: 1h 52.7% / 51.8% against 52.5% / 51.7% (2 of 4, 2 of 4); 3h 52.7% / 54.1% against 54.2% / 53.1% (0 of 4, 4 of 4).
- `week_month_levels` ❌ −1.29 / −3.29 (stopped after 3 runs).
- `candles_wide_range` ➖ +0.52 / −1.33.
- `fed_minutes` ❌ −1.08 / −1.76 (stopped after 3 runs).
- Gold and forex: waiting for the Mac.

## Day 16 · 2026-12-21 · models, chart patterns, candle patterns, news

### Mac scoreboard (2026-12-20 21:12 PST): day 14 on all markets
- GOLD: `extra trees + boosting blend` is the FIRST model to pass the both-years rule on gold. Fair test (most-sure 10%):
  55.7% / 54.1% against 54.3% / 53.0% now (4 of 4, 4 of 4) ✅. When ≥ 55% sure: 56.4% / 55.0% against 53.3% / 52.1%
  (4 of 4, 3 of 4; 1,309 calls against 2,717). Per candle size: 1h 54.1% / 55.7% against 51.9% / 55.0% (3 of 4, 3 of 4);
  3h 50.1% / 43.2% against 51.3% / 43.0% (0 of 4, 1 of 4): on 3h candles gold is bad on 2026 for every model.
  The gain is about 1 point on two years, so the 12-year check decides: the blend is now in it (Mac, next round).
  `v_reversal` ➖ −0.22 / −1.86; `candles_outside_bar` ➖ −1.19 / −0.97; `fed_surprise` ❌ −3.42 / −2.66.
- GOLD, 12-year check of `gold_cousins`: still the first run (data from 2021 only); the re-run with full history is to come.
- FOREX: blend fair test 50.9% / 52.5% against 51.0% / 51.1% (2 of 4, 4 of 4) ➖. Per candle size: 1h 51.8% / 50.7% against
  51.0% / 50.4% (3 of 4, 4 of 4); 3h 50.5% / 50.7% against 49.3% / 47.9% (4 of 4, 4 of 4): better than now, still a coin flip.
  `candles_outside_bar` ➖ −0.22 / +2.93; `fed_surprise` ➖ +0.99 / −1.67; `v_reversal` ➖ −1.85 / +0.55.
- CRYPTO (Mac sample): blend fair test 53.8% / 51.4% against 53.1% / 51.0% (4 of 4, 3 of 4) ✅ small; per candle size 1h
  53.2% / 51.3% against 51.8% / 51.0% (4 of 4, 4 of 4) ✅; 3h (2 of 4, 4 of 4) ➖. The cloud sample said ➖ for the blend.
  `v_reversal` ➖ +0.28 / +0.47; `candles_outside_bar` ➖; `fed_surprise` ❌ −4.00 / −2.18.
- `fed_words`, `gold_cousins` and day 15 are not on the 2025 / 2026 boards yet.

### 1 · Models
- `three-way blend (extra trees, boosting, additive)`: day 14's blend plus a third voice, additive boosting (the model
  that did best on gold 2026). Equal weights (model averaging: Breiman 1996).

### 2 · Chart patterns
- `week_open`: the weekend gap (gold and forex close for the weekend): gap between Friday's close and the week's first
  price, whether it has been filled, and the move since the week opened ("gaps get filled": Bulkowski, Encyclopedia of
  Chart Patterns, gaps). On crypto there is no gap, only the move since Monday's open. No-future check: 0 of 28 changed.

### 3 · Candle patterns
- `candles_tower`: tower top / bottom (Nison, Japanese Candlestick Charting Techniques: a tall candle, 1 to 3 small ones,
  a tall candle the other way) and railroad tracks (two tall opposite candles side by side). No-future check: 0 of 28.

### 4 · News
- `gold_clock`: SCHEDULED times that matter for gold, all known years ahead: the two London gold price auctions (10:30 am
  and 3 pm London; LBMA; price behaviour around the fix: Caminschi and Heaney 2014), the New York gold futures session,
  the weekly US jobless numbers (Thursday 8:30 am New York), the monthly options day, the last days of the month.
  No data to download. No-future check: 0 of 28.
- FRED still refuses the cloud, and there is still no source for past inflation-report dates.

### Crypto results (cloud, 1h and 3h), points on 2025 / 2026
- `three-way blend (extra trees, boosting, additive)` ➖: when ≥ 55% sure 55.9% / 54.1% against 53.9% / 53.9% (4 of 4, 3 of 4),
  but on 2,479 calls against 6,987. Fair test (most-sure 10%): 53.3% / 52.3% against 53.0% / 52.7% (3 of 4, 0 of 4).
  Per candle size: 1h 52.9% / 51.6% against 52.5% / 51.7% (3 of 4, 2 of 4); 3h 54.1% / 54.3% against 54.2% / 53.1% (2 of 4, 4 of 4).
- `week_open` ➖ +0.30 / −1.04 (no weekend gap on crypto, so only the move since Monday's open was tested here).
- `candles_tower` ❌ −0.93 / −0.30.
- `gold_clock` ❌ −0.77 / −1.33 (stopped after 3 runs). It was made for gold; that result comes from the Mac.
- Gold and forex: waiting for the Mac.

## Day 15 · 2026-12-20 · models, chart patterns, candle patterns, news

### Mac scoreboard since yesterday
- Nothing new (last update 2026-12-19 11:20 PST). A round now also runs the model-per-candle-size test, so it takes longer.
  Still to come from the Mac: day 14 on gold and forex, and the 12-year check of `gold_cousins` with its full history.

### 1 · Models
- `stacking (three models, learned weights)`: stacked generalization (Wolpert 1992). Careful extra trees, gradient boosting
  and smooth additive curves each answer on examples they did not learn from; a small fourth model learns how much to
  trust each one. Day 14's blend used fixed equal weights.

### 2 · Chart patterns
- `darvas_box`: Darvas box (Nicolas Darvas, How I Made $2,000,000 in the Stock Market): a new high that holds for 3
  candles, then a low that holds for 3 candles, make a box; where price sits in it, its height and age, and a close out
  of the top or bottom. No-future check: 0 of 28 changed.

### 3 · Candle patterns
- `three_line_break`: three-line break chart (Nison, Beyond Candlesticks): built from closes only; the direction flips
  only when the close passes the last three lines. Direction, lines in a row, time since the flip, room to the flip
  level. No-future check: 0 of 28 changed.

### 4 · News
- `fed_expected`: what the market EXPECTS the Fed to do: the rate priced by Fed funds futures (100 minus the price), the
  3-month US bill rate and the gap between them, with changes over 1, 5 and 20 days (the idea behind CME FedWatch;
  Kuttner 2001). Yahoo Finance chart data, free, no key; download in `research/macro.py`; used from the next day.
  No-future check: 0 of 28. Also added to the 12-year check on the Mac.
- FRED still refuses the cloud (403), so the European central bank's rate could not be added here.

### Crypto results (cloud, 1h and 3h), points on 2025 / 2026
- `stacking (three models, learned weights)` ➖: when ≥ 55% sure 56.8% / 53.6% against 53.9% / 53.9% (4 of 4, 1 of 4).
  Fair test (most-sure 10%): 53.8% / 51.9% against 53.0% / 52.7% (4 of 4, 0 of 4). Better on 2025 only. It is also about
  ten times slower to train, so the per-candle-size test was not run for it in the cloud.
- `darvas_box` ❌ −1.65 / −0.41 (stopped after 3 runs).
- `three_line_break` ❌ −0.95 / −1.22 (stopped after 3 runs).
- `fed_expected` ❌ −1.67 / −4.23 (stopped after 3 runs).
- Gold and forex: waiting for the Mac.

## Day 14 · 2026-12-19 · models, chart patterns, candle patterns, news

### Mac scoreboard (2026-12-18 20:48 and 2026-12-19 11:20 PST)
- GOLD, Rahul's idea (a kind of model per candle size, most-sure 10%): 1h: now 51.9% / 55.0%; `extra trees` 57.5% / 54.5%
  (4 of 4, 1 of 4): better on 2025 only, like every other kind. 3h: now 51.3% / 43.0%; `random forest` 52.2% / 46.0%
  (3 of 4, 3 of 4) but still under 50% on 2026. No kind of model wins on gold on both years.
- GOLD, 12-year check of `additive boosting`: 52.5% of sure calls right against 51.2% now, but 10,498 calls against 36,558
  and above 50% in 7 of 12 years against 8 of 12. Slightly better, not a clear win.
- GOLD, 12-year check of `gold_cousins`: 51.4% against 51.2%. BUT the Mac's download only had data from about 2021, so
  2015 to 2021 are identical to now. In the five years with data: 2022 +0.2, 2023 −1.1, 2024 +2.9, 2025 +4.7, 2026 +0.4
  points. A possible sign. The download is now done in 2-year pieces and the check runs again with the full history.
- GOLD, day 13: `smooth additive curves (GAM)` fair test 50.1% / 52.8% against 54.3% / 53.0% ❌; `volatility_contraction` ➖
  −0.51 / −1.18; `candles_failed` ➖ 0.00 / −1.22. `fed_words` and `gold_cousins` not on the 2025 / 2026 board yet.
- FOREX, model per candle size: 1h: nothing clear (all about 50 to 51%). 3h: now 49.3% / 47.9%; `smooth additive curves (GAM)`
  50.7% / 54.2% (4 of 4, 4 of 4) ✅; `curved border (kernel machine)` 50.8% / 54.8% (3 of 4, 4 of 4) ✅; `additive boosting`
  49.9% / 52.5% (3 of 4, 4 of 4) ✅. Better than now, but 2025 is still a coin flip.
- FOREX, day 13: GAM fair test 49.9% / 51.9% (0 of 4, 4 of 4) ➖; `volatility_contraction` ➖; `candles_failed` ➖.
  12-year check of `gold_cousins`: 49.8% against 49.8%.
- CRYPTO (Mac sample), model per candle size: 1h: now 51.8% / 51.0%; `careful extra trees` 53.7% / 52.0% (4 of 4, 4 of 4) ✅;
  `extra trees` 53.5% / 51.6% (4 of 4, 4 of 4) ✅. The cloud sample said the same, so crypto 1h is confirmed in both samples.
  3h: nothing passes on the Mac (`extra trees` 3 of 4, 2 of 4), the cloud said ✅: mixed.
- CRYPTO (Mac sample), day 13: `volatility_contraction` ✅ +1.06 / +0.80 (6 of 6, 5 of 6), the cloud said ❌: mixed.
  `candles_failed` ➖; GAM ❌.

### 1 · Models
- `extra trees + boosting blend`: the average of careful extra trees (best on crypto 1h in both samples) and the gradient
  boosting used now (model averaging: Breiman 1996; extra trees: Geurts, Ernst, Wehenkel 2006).

### 2 · Chart patterns
- `v_reversal`: V-shaped turn (Bulkowski, Encyclopedia of Chart Patterns: V bottoms and V tops): a sharp fall straight
  into a sharp recovery, low in the middle of the last 12 or 24 candles. No-future check: 0 of 28 changed.

### 3 · Candle patterns
- `candles_outside_bar`: outside bar (high higher AND low lower than the candle before), which way it closed, an
  outside bar after an inside bar, two in a row (Larry Williams, Long-Term Secrets to Short-Term Trading). No-future check: 0 of 28.

### 4 · News
- `fed_surprise`: how surprised the market was by the last rate decision: the jump in the 2-year interest rate on the
  decision day (Kuttner 2001; Gürkaynak, Sack, Swanson 2005). Uses the daily 2-year rate already downloaded; used from
  the day after. No-future check: 0 of 28.
- Tried and stopped: the European central bank's rate for forex. FRED refused the cloud today (403), so it could not be checked.

### Crypto results (cloud, 1h and 3h), points on 2025 / 2026
- `extra trees + boosting blend` ➖: when ≥ 55% sure 54.2% / 54.3% against 53.9% / 53.9% (4 of 4, 3 of 4), but the fair test
  (most-sure 10%) says 53.5% / 52.7% against 53.0% / 52.7% (3 of 4, 2 of 4). Per candle size: 1h 52.9% / 51.9% against
  52.5% / 51.7% (3 of 4, 3 of 4); 3h 54.1% / 53.4% against 54.2% / 53.1% (2 of 4, 3 of 4). A hair better at most;
  `careful extra trees` alone is better per candle size (1h 53.3% / 52.8%, 3h 55.6% / 54.2%).
- `v_reversal` ❌ −0.86 / −1.11 (stopped after 3 runs).
- `candles_outside_bar` ➖ −0.14 / −0.95 (2 of 6, 0 of 6).
- `fed_surprise` ❌ −4.77 / −3.91 (stopped after 3 runs).
- `gold_cousins` on crypto ❌ −2.50 / −4.43 (stopped after 3 runs). It was made for gold; that result comes from the Mac.
- Gold and forex: waiting for the Mac.

## Rahul's idea · 2026-12-19 · a different kind of model for each candle size (`python -m research.model_choice --test tf`)

Each kind of model learns from ONE candle size only and is scored on that candle size only (most-sure 10% of calls, 4 runs).
- CRYPTO (cloud), 1h: now 52.5% / 51.7%. `extra trees` 53.5% / 52.9% (3 of 4, 4 of 4) ✅; `careful extra trees` 53.3% / 52.8%
  (3 of 4, 4 of 4) ✅. Nothing else wins on both years.
- CRYPTO (cloud), 3h: now 54.2% / 53.1%. `careful extra trees` 55.6% / 54.2% (4 of 4, 4 of 4) ✅; `extra trees` 54.8% / 54.7%
  (3 of 4, 4 of 4) ✅; `smooth additive curves (GAM)` 55.1% / 53.5% (3 of 4, 3 of 4) ✅; `second opinion` 54.1% / 55.0% (3 of 4, 4 of 4).
- So the same family (extra trees) wins on both candle sizes, by about 1 point. Gold and forex: waiting for the Mac.
  Nothing changed in the app.
- Also added the same day: `gold_cousins` (yesterday's silver, gold-mining shares, copper, the gold fund GLD and the gold
  fear index; Yahoo Finance chart data, free, no key; download in `research/macro.py`; no-future check 0 of 28; in the
  12-year check). Gold and forex: waiting for the Mac.

## Day 13 · 2026-12-18 · models, chart patterns, candle patterns, news

### Mac scoreboard (2026-12-18 10:40 PST): day 12 on all markets
- GOLD: `curved border (kernel machine)` fair test (most-sure 10%) 53.8% / 51.1% against 54.3% / 53.0% now (1 of 4, 1 of 4) ❌.
  `fed_decision` ➖ +1.14 / −0.95 (4 of 6, 2 of 6); `renko_bricks` ➖ +0.39 / −1.33; `candles_three_bar_4` ➖ −0.90 / −0.76.
- FOREX: kernel machine fair test 48.5% / 51.7% against 51.0% / 51.1% (0 of 4, 3 of 4) ➖. `fed_decision` ➖ −1.43 / +0.69;
  `renko_bricks` ➖ −2.22 / +1.82; `candles_three_bar_4` ➖ −0.97 / 0.00.
- CRYPTO (Mac sample): `fed_decision` ✅ +2.10 / +1.84 (6 of 6, 6 of 6). The cloud sample also said ✅ (+1.51 / +0.73), so both
  samples agree. `renko_bricks` ✅ +0.59 / +2.09 (5 of 6, 6 of 6), but the cloud sample said ➖ (−0.14 / −0.62): mixed.
  `candles_three_bar_4` ➖ +0.61 / +0.47. Kernel machine fair test 52.4% / 51.3% against 53.1% / 51.0% (1 of 4, 3 of 4) ➖.
- 12-year check of additive boosting and of `fed_decision` on gold: not there yet (the Mac uses new code one round later).
- Correction to day 12: three inside and three outside were already among the model's 18 candle patterns; only advance
  block and stalled pattern were new in `candles_three_bar_4`.

### 1 · Models
- `smooth additive curves (GAM)`: generalized additive model (Hastie and Tibshirani 1990). Like day 11's additive boosting
  (the first sign on gold), every input gets its own curve and the curves are added up, but each curve is one smooth
  line (a spline) instead of many small steps.

### 2 · Chart patterns
- `volatility_contraction`: volatility contraction pattern (Minervini, Trade Like a Stock Market Wizard): after a run-up,
  each block of 8 candles has a smaller range than the one before, volume dries up, price rests near the top of its
  range. No-future check: 0 of 28 changed.

### 3 · Candle patterns
- `candles_failed`: FAILED patterns (Bulkowski, Encyclopedia of Candlestick Charts: a failed pattern is a signal the
  other way): a bullish engulfing or hammer whose low is broken within 3 candles, a bearish engulfing or shooting star
  whose high is broken, and the same patterns when confirmed. No-future check: 0 of 28 changed.

### 4 · News
- `fed_words`: the TEXT of all 95 scheduled Fed statements since 2015 (federalreserve.gov, free, no key): how tight or
  easy the wording is (small word list), how it changed from the meeting before, how much of the text was rewritten,
  whether anyone voted against (wording changes move markets: Ehrmann and Talmi 2020). Used only after the 2 pm release.
  Download added to `research/macro.py`. No-future check: 0 of 28. Note: the Fed changed its statement layout in June
  2026 (much shorter text), which makes the wording score jump there.
- Follow-up on `fed_decision` (✅ on crypto in both samples): tested on top of `roc_12`, the input the crypto app model
  already uses, to see if it still adds something there.

### Crypto results (cloud, 1h and 3h), points on 2025 / 2026
- `smooth additive curves (GAM)` ➖: when ≥ 55% sure 55.8% / 50.0% against 53.9% / 53.9% (4 of 4, 0 of 4). Fair test
  (most-sure 10%): 53.4% / 50.9% against 53.0% / 52.7% (3 of 4, 0 of 4). Better on 2025 only.
- `volatility_contraction` ❌ −0.50 / −1.34 (stopped after 3 runs).
- `candles_failed` ➖ +0.53 / −0.30 (5 of 6, 3 of 6).
- `fed_words` ❌ −1.90 / −5.41 (stopped after 3 runs).
- `fed_decision` on top of `roc_12` (12 runs each): `roc_12` alone +0.49 / +0.95; `roc_12` + `fed_decision` +2.15 / +1.26.
  So it adds +1.66 / +0.31 (better in 11 of 12 and 9 of 12 runs).
- `fed_decision`, year by year on crypto (learn up to June, predict July to December, 2018 to 2026): right 51.7% of sure
  calls against 52.2% without it. Better in 6 of 9 years (2020, 2021, 2022, 2024, 2025, 2026), worse in 2018, 2019, 2023;
  above 50% in 9 of 9 years against 7 of 9. So: clearly better on 2025 and 2026, NOT clearly better over nine years.
  Nothing changed in the app.
- Gold and forex: waiting for the Mac.

## Day 12 · 2026-12-17 · models, chart patterns, candle patterns, news

### Mac scoreboard (2026-12-16 23:38 PST): day 11 on all markets
- GOLD: `additive boosting (no interactions)` is the first model to show a sign on gold. When ≥ 55% sure: 55.4% / 59.4%
  (3 of 4, 4 of 4), but on only 581 calls. Fair test (most-sure 10%): 53.3% / 56.1% against 54.3% / 53.0% now
  (2 of 4 on 2025, 4 of 4 on 2026). Better on 2026 only, so it does NOT pass the both-years rule. So the 12-year check
  can now test a kind of model too (`python -m research.half_years --model "additive boosting (no interactions)"`), and the
  Mac tester runs it on gold and forex by itself. Result: waiting for the Mac.
  `ichimoku` ➖ +0.24 / −0.10; `candles_exhaustion` ➖ −1.69 / +0.10; `wiki_attention` ❌ −5.06 / −2.14 (stopped after 3 runs).
- FOREX: additive boosting fair test 48.8% / 50.3% (0 of 4, 1 of 4) ❌. `ichimoku` ➖ −0.82 / +1.86;
  `candles_exhaustion` ➖ −0.20 / +1.18; `wiki_attention` ➖ +0.66 / +0.08.
- CRYPTO (Mac sample): additive boosting fair test 51.5% / 50.0% (0 of 4, 1 of 4) ❌. `candles_exhaustion` ➖ +0.08 / +2.51
  (4 of 6, 6 of 6); `ichimoku` ➖ −0.54 / +1.09; `wiki_attention` ➖ −1.83 / −1.25.
- 12-year check: nothing new yet (`news_tone` and `wiki_attention` still to come).

### 1 · Models
- `curved border (kernel machine)`: the idea behind support vector machines (Hastie, Tibshirani, Friedman, The Elements
  of Statistical Learning, ch. 12; fast version: Williams and Seeger 2001, scikit-learn's Nystroem). It compares each
  moment with 300 landmark moments and draws a smooth curved border between UP and DOWN. Five of them, each on 40,000 examples.

### 2 · Chart patterns
- `renko_bricks`: Renko chart (Nison, Beyond Candlesticks): ignores time and draws a brick only when price has moved a
  set distance. Inputs: which way the last brick went, bricks in a row, candles since the last brick and since the last
  turn. The brick size is fixed before each candle. No-future check: 0 of 28 changed.

### 3 · Candle patterns
- `candles_three_bar_4`: three inside up / down, three outside up / down (a reversal candle confirmed by the next
  candle), advance block and stalled pattern (three candles one way, each weaker) (Bulkowski, Encyclopedia of
  Candlestick Charts; Nison). No-future check: 0 of 28 changed.

### 4 · News
- `fed_decision`: what the US central bank actually DID, not only when: raised, cut or held at the last meeting, the
  direction over the last 8 meetings, meetings since the last change. From the Fed's target rate on FRED (`DFEDTARU`,
  free, no key), used only after the 2 pm announcement. Download added to `research/macro.py`. No-future check: 0 of 28.
- Inflation-report dates: still no source. FRED's public release calendar only goes back to 2025; bls.gov blocks scripts.

### Crypto results (cloud, 1h and 3h), points on 2025 / 2026
- `curved border (kernel machine)` ➖: when ≥ 55% sure 51.1% / 53.8% against 53.9% / 53.9% (0 of 4, 2 of 4). Fair test
  (most-sure 10%): 52.6% / 52.0% against 53.0% / 52.7% (2 of 4, 2 of 4). No better.
- `renko_bricks` ➖ −0.14 / −0.62 (2 of 6, 1 of 6).
- `candles_three_bar_4` ➖ +0.64 / −0.40 (6 of 6, 3 of 6): better on 2025 only.
- `fed_decision` ✅ small: +1.51 / +0.73 (5 of 6, 5 of 6). Passes the both-years rule on crypto in the cloud sample.
  Caution: the Fed meets only 8 times a year, so these inputs change rarely and may simply mark "which period we are in";
  the other interest-rate input (`macro_daily`) did not help. Needs the Mac's result on all markets before it counts.
  Added to the 12-year check on the Mac. Nothing changed in the app.
- Gold and forex: waiting for the Mac.

## Day 11 · 2026-12-16 · models, chart patterns, candle patterns, news

### Mac scoreboard since yesterday
- Nothing new (last update 2026-12-15 13:27 PST). The round with the day 10 items is still running; rounds now take
  about 20 hours because the list of models and inputs has grown.

### Mac scoreboard (2026-12-16 15:24 PST): day 10 on all markets
- GOLD: `macro_daily` (interest rates) on 2025 / 2026 ❌ −6.02 / −3.70 (stopped after 3 runs). 12-year check with
  `expectations_daily`: 50.1% against 51.2% now. So every outside-information input is worse or equal on gold.
  `wick_pressure` ➖ +0.71 / +0.24 (4 of 6 both); `volume_profile` ➖ +1.32 / −0.65; `news_volume` ➖ −2.74 / −1.17.
  Nearest neighbours, fair test: 53.5% / 50.1% against 54.3% / 53.0% (2 of 4, 0 of 4) ❌.
- FOREX: all ➖; 12-year check with `expectations_daily` 49.7% against 49.8%. Nearest neighbours ❌.
- CRYPTO (Mac sample): `wick_pressure` ✅ small (+0.55 / +0.66, 5 of 6 both), the cloud sample said ➖ (+0.45 / −1.27): mixed.
  `volume_profile` ➖ (+0.35 / +1.19); `macro_daily` ➖; `news_volume` ❌.

### 1 · Models
- `additive boosting (no interactions)`: every input gets its own curve and the curves are added up; no input may change
  the meaning of another ("explainable boosting": Lou, Caruana, Gehrke 2012). Much less room to memorise noise.

### 2 · Chart patterns
- `ichimoku`: Ichimoku cloud: price above or below the cloud, cloud thickness, fast line against slow line
  (Hosoda; StockCharts ChartSchool). The cloud drawn at a candle was fixed 26 candles earlier, so no future data.

### 3 · Candle patterns
- `candles_exhaustion`: after 3 or more candles one way, a climax candle (biggest range and volume in 20 candles) or a
  long-legged doji (Wyckoff buying / selling climax; Nison).

### 4 · News
- `wiki_attention`: how many people read the Wikipedia pages on gold, gold as an investment, bitcoin, inflation, the US
  central bank, recession, interest rates and stock market crashes, daily since July 2015 (wikimedia.org page-view
  service, free, no key; Moat et al. 2013). Used with two days of delay. Download is in `research/macro.py`; also in
  the 12-year check on the Mac.

### Crypto results (cloud, 1h and 3h), points on 2025 / 2026
- `additive boosting (no interactions)` ➖: almost never ≥ 55% sure (100 calls against 6,987). Fair test (most-sure 10%):
  52.5% / 51.6% against 53.0% / 52.7% (1 of 4, 1 of 4). Slightly worse: the interactions between inputs do carry something.
- `ichimoku` ❌ −0.75 / −1.00 (1 of 6, 1 of 6).
- `candles_exhaustion` ➖ +0.11 / −0.43.
- `wiki_attention` ❌ −3.61 / −3.68 (stopped after 3 runs).

## Day 10 · 2026-12-15 · models, chart patterns, candle patterns, news

### Mac scoreboard (2026-12-15 13:27 PST): days 8 and 9 on all markets, and the first 12-year checks of outside information
**GOLD: outside information does not help either.**
- 12-year check (learn up to June, predict July to December; right when ≥ 55% sure, all years together):
  the model now 51.2% (above 50% in 8 of 12 years); with `macro_daily` (interest rates, fear index) 50.7% (6 of 12);
  with `news_uncertainty` 50.4% (7 of 12). Neither is better.
- 2025 / 2026 points: `expectations_daily` ❌ −3.11 / −5.21; `news_tone` ❌ −4.75 / −2.41 (the Mac did get the news data);
  `news_uncertainty` ➖ +0.23 / −1.95; `fib_pullback` ➖ +1.20 / +0.54 (4 of 6 both); `divergence` ➖ +1.27 / −1.52;
  `candles_with_volume` ➖ +1.59 / −1.36; `candles_bigger` ❌ −2.36 / −2.89; `regression_channel` ❌ −2.54 / −2.78.
- Models, fair test (most-sure 10%): now 54.3% / 53.0%; second opinion 53.1% / 51.7% (1 of 4, 1 of 4);
  calibrated 54.4% / 51.9% (2 of 4, 1 of 4). No better.
- `macro_daily` has no 2025 / 2026 row yet: an earlier round ran before the data was downloaded and marked it
  "no data" for good. Fixed today (an input without data is now tried again next round).

**FOREX:** 12-year check: now 49.8%; with `macro_daily` 50.1%; with `news_uncertainty` 50.1%. All a coin flip.
`expectations_daily` ❌ −4.16 / −4.05; `fib_pullback` ❌; the rest ➖. Calibrated model: 52.2% / 54.8% against 51.8% / 53.0%
when ≥ 55% sure (3 of 4, 4 of 4), but fair test 51.3% / 51.0% against 51.0% / 51.1% (3 of 4, 1 of 4) ➖.

**CRYPTO (Mac sample):** `divergence` ✅ small (+0.65 / +0.47, 5 of 6 both); the cloud sample said ➖ (+0.32 / +0.20), so mixed.
`regression_channel` ➖ (+0.43 / +1.51), `candles_bigger` ➖ (−0.18 / +1.70), `news_tone` ➖ (−1.80 / +2.62), the rest ➖.

### 1 · Models
- `similar past moments (nearest neighbours)`: a different family: find the 300 most similar past moments and see what
  happened next (Hastie, Tibshirani, Friedman, *The Elements of Statistical Learning*, ch. 13). Five of them averaged.

### 2 · Chart patterns
- `volume_profile`: the price where most trading happened in the last 100 candles (point of control) and the zone holding
  70% of the volume (Steidlmayer's Market Profile; Dalton, *Mind over Markets*).

### 3 · Candle patterns
- `wick_pressure`: over the last 5 and 10 candles, are the upper wicks longer than the lower ones, and how many long wicks
  point the same way (rejection wicks: Nison; Al Brooks, *Reading Price Charts Bar by Bar*).

### 4 · News
- `news_volume`: news ATTENTION from GDELT: each day, what share of all the world's news is about gold, the US central
  bank, inflation, bitcoin and war. Same free source as `news_tone`; the download is in `research/macro.py`.
- `news_tone` is now also in the 12-year check on the Mac.

### Crypto results (cloud, 1h and 3h), points on 2025 / 2026
- `similar past moments (nearest neighbours)` ❌: when ≥ 55% sure 51.8% / 52.9% against 53.9% / 53.9% now (0 of 4, 0 of 4).
  Fair test (most-sure 10%): 51.9% / 52.4% against 53.0% / 52.7% (0 of 4, 1 of 4). Worse.
- `volume_profile` ➖ +1.00 / +0.01 (5 of 6, 3 of 6): 2025 only.
- `wick_pressure` ➖ +0.45 / −1.27 (5 of 6, 0 of 6).
- `news_volume` ❌ −3.08 / −0.93 and `news_tone` ❌ −7.38 / −3.51, on the few topics the cloud could download
  (the Mac has the full data: its crypto result for `news_tone` was ➖ −1.80 / +2.62).

## Day 9 · 2026-12-14 · models, chart patterns, candle patterns, news

### Mac scoreboard since yesterday
- Nothing new yet (last update 2026-12-13 23:46 PST). The round with the gold interest-rate test and the day 8 items is still running.

### 1 · Models
- `calibrated gradient boosting`: the model now, with its sureness corrected so that "55% sure" really means right 55%
  of the time (Niculescu-Mizil and Caruana 2005; scikit-learn CalibratedClassifierCV, isotonic).

### 2 · Chart patterns
- `regression_channel`: the best-fit straight line through the last 50 candles: steepness, how well price follows it,
  where price sits in the channel (Raff regression channel; StockCharts ChartSchool).
- `fib_pullback`: how far price has pulled back into the last swing move; 38% to 62% is the classic turning zone
  (Murphy, *Technical Analysis of the Financial Markets*; Babypips).

### 3 · Candle patterns
- `candles_bigger`: the bigger candle: today's daily candle so far and the shape of yesterday's finished daily candle
  (hammer / shooting star, engulfing, size). Multi-timeframe candle reading (Nison; Al Brooks).

### 4 · News
- `news_tone`: GDELT (gdeltproject.org, free, no key): each day, how positive or negative the world's news stories are
  about gold, the US central bank, inflation, bitcoin and war, back to 2017. The download is in `research/macro.py`.
  GDELT refuses this cloud computer (too many requests from its address), so it could not be tested here. The Mac tries
  the download each round; the input is skipped where the data is missing.
- `expectations_daily`: what the market expects after the news: expected inflation (5 and 10 years), the broad US dollar,
  oil (FRED: T5YIE, T10YIE, DTWEXBGS, DCOILWTICO). Yesterday's value only. Also in the 12-year check on the Mac.
- Inflation (CPI) release dates: still no source that lets an automatic reader in.

### Crypto results (cloud, 1h and 3h), points on 2025 / 2026
- `calibrated gradient boosting` ➖: when ≥ 55% sure 54.7% / 57.8% against 53.9% / 53.9% now (3 of 4, 2 of 4), but on only
  555 calls against 6,987. Fair test (most-sure 10%): 53.7% / 52.3% against 53.0% / 52.7% (2 of 4, 1 of 4). Not a real gain.
- `regression_channel` ➖ +0.16 / −0.41.
- `fib_pullback` ❌ −0.89 / −1.05 (stopped after 3 runs). **A mistake caught here:** the first version (`fib_retrace`) scored
  +2.81 / +3.04, 6 of 6 on both years, far more than anything before. Check: its value at a candle changed when later
  candles were hidden (4 of 28 test candles), so it was seeing the future (the swing list corrects old swings when a more
  extreme one appears later). Rewritten to use swings only as they become known; the gain disappeared.
  The same check: `three_drives` changes on 2 of 28 candles, so its small ✅ on forex is not reliable. `quasimodo`,
  `abcd_harmonic`, `divergence`, `regression_channel`, `candles_bigger`: 0 of 28, clean.
- `candles_bigger` ❌ −1.29 / −0.99 (stopped after 3 runs).
- `expectations_daily` ➖ −0.33 / −3.38 on crypto (made for gold; waiting for the Mac).
- `news_tone`: only one topic (war) could be downloaded here, not tested in the cloud.

## Day 8 · 2026-12-13 · models, chart patterns, candle patterns, news

### Mac scoreboard (2026-12-13 23:46 PST): the day 7 items on all markets
- GOLD: `three_drives` ➖ (+0.44 / +0.57, 4 of 6 both), `candles_trap_2` ➖ (−0.29 / +0.02). Careful extra trees, fair test
  (most-sure 10%): 54.9% / 53.2% against 54.3% / 53.0% now (1 of 4, 3 of 4) ➖. Nothing new for gold.
- GOLD `macro_daily` (interest rates) and the 12-year check: NOT run. This round started with the tester's older code
  (it loads its code before it pulls), so the daily numbers were never downloaded. The next round runs it.
- FOREX: `three_drives` ✅ small (+1.01 / +0.14, 5 of 6 both). Careful extra trees fair 50.3% / 53.0% against 51.0% / 51.1% (0 of 4, 4 of 4) ➖.
- CRYPTO: careful extra trees fair 53.9% / 52.0% against 53.1% / 51.0% (4 of 4 both) on the Mac's sample; the cloud sample
  said 54.0% / 52.5% against 53.0% / 52.7% (➖). Mixed, small. `three_drives` ➖ (+0.94 / +0.49), `candles_trap_2` ➖.

### 1 · Models
- `second opinion (two models)`: "meta-labeling" (López de Prado, *Advances in Financial Machine Learning*, 2018, ch. 3).
  The first model says UP or DOWN. A second model has watched the first one's past calls and says how likely THIS call
  is to be right. Crypto result: see below.

### 2 · Chart patterns
- `divergence`: price makes a new high but RSI / MACD does not (regular divergence), plus hidden divergence
  (Murphy, *Technical Analysis of the Financial Markets*; Babypips divergence cheat sheet). Checked at swing points only.

### 3 · Candle patterns
- `candles_with_volume`: the same candle signals, counted stronger on a loud candle (much more trading than usual) and
  weaker on a quiet one (Nison and Bulkowski both say volume confirms a candle pattern).

### 4 · News
- `news_uncertainty`: two free DAILY indexes built by counting newspaper stories about economic uncertainty
  (Baker, Bloom and Davis, policyuncertainty.com; served by FRED as USEPUINDXD and WLEMUINDXD, back to 1985, no key).
  This is the first input made from real news text. Yesterday's value only. Also added to the 12-year check on the Mac.
- Still open: inflation (CPI) release dates (the official site refuses automatic readers), and GDELT news tone
  (free, back to 2017, but it refused this cloud computer for too many requests; the Mac could fetch it).

### Crypto results (cloud, 1h and 3h), points on 2025 / 2026
- `second opinion (two models)` ➖: when ≥ 55% sure 55.9% / 53.6% against 53.9% / 53.9% now (better in 4 of 4, 1 of 4 runs),
  on far fewer calls (2,159 against 6,987). Fair test (most-sure 10%): 53.4% / 53.1% against 53.0% / 52.7% (2 of 4, 2 of 4). Not a real gain.
- `divergence` ➖ +0.32 / +0.20 (3 of 6, 4 of 6).
- `candles_with_volume` ❌ −0.44 / −1.21 (stopped after 3 runs).
- `news_uncertainty` ❌ −2.64 / −2.94 (stopped after 3 runs). Crypto does not follow this news index; gold and forex are tested on the Mac.

## Day 7 · 2026-12-12 · models, chart patterns, candle patterns, news

### Mac scoreboard since yesterday (2026-12-11 22:03 PST): the day 6 items on all markets
- **The fair test on GOLD (same number of calls for every model): the gold "winners" are not better.** Most-sure 10% of calls,
  2025 / 2026: now 54.3% / 53.0%; random forest 55.9% / 52.1% (2 of 4, 1 of 4); careful boosting 55.5% / 51.6% (3 of 4, 0 of 4);
  blend 56.7% / 53.0% (4 of 4, 2 of 4). They looked better in test A only because they make fewer calls
  (blend: 59.0% / 56.8% on 703 calls against 2,717). Extra trees 56.2% / 53.8% (3 of 4, 3 of 4): the only small sign.
- Fair test, FOREX: careful boosting 51.6% / 52.1% against 51.0% / 51.1% (3 of 4, 4 of 4), about half a point. Extra trees 2026 only.
- Fair test, CRYPTO (Mac): extra trees 53.8% / 51.7% against 53.1% / 51.0% (3 of 4, 4 of 4), about half a point. Others equal.
- Inputs: quasimodo and candles_price_action_3: no real difference on gold, forex or crypto.

### 1. Models
| Model | Where from | Crypto (cloud) | Gold / forex |
|---|---|---|---|
| careful extra trees (400 trees, bigger leaves, half the inputs per split) | follow-up on extra trees, the only model with a sign in the fair test on gold and crypto | when ≥ 55% sure 54.3% / 53.4% against 53.9% / 53.9% (3 of 4, 1 of 4). Fair test, most-sure 10%: 54.0% / 52.5% against 53.0% / 52.7%: better on 2025 only. No real difference | waiting for the Mac |

### 2. Chart patterns
| Pattern | Where from | Crypto 2025 | Crypto 2026 | Gold / forex |
|---|---|---|---|---|
| three_drives (three pushes to new highs or lows, each weaker) | harmonic / price-action pattern catalogues | +0.42 | −0.72: no real difference | waiting for the Mac |

### 3. Candle patterns
| Pattern | Where from | Crypto 2025 | Crypto 2026 | Gold / forex |
|---|---|---|---|---|
| candles_trap_2 (hikkake, failed outside candle) | Dan Chesler's hikkake pattern; price-action trap set-ups | −0.40 | −1.27: worse | waiting for the Mac |

### 4. News / outside information
| Step | Where from | Crypto 2025 | Crypto 2026 | Gold / forex |
|---|---|---|---|---|
| macro_daily: yesterday's US 10-year and 2-year rates, the real rate, the rate curve and the fear index (level, 1 / 5 / 20-day change). Free from FRED, no key (`python -m research.macro`) | gold's known drivers: real interest rates and risk mood | +0.14 | −1.86: no real difference (it was built for gold) | waiting for the Mac (also gets the 12-year check there) |

The Mac's automatic tester now downloads these numbers by itself each round, and runs the 12-year check
(`python -m research.half_years --idea macro_daily`) on gold and forex.

## Rahul's test · 2026-12-12 · learn from 6 months, predict the next 6 months, every year (`python -m research.half_years`)

CRYPTO (cloud copy; 1h and 3h; right when ≥ 55% sure). Gold and forex: to be run on the Mac.

| Year | Support / resistance | Candle patterns | Both | Both, learning from everything before July |
|---|---|---|---|---|
| 2015 | 52.9% | 54.1% | 54.6% | 54.6% |
| 2016 | 55.1% | 55.5% | 57.0% | 57.0% |
| 2017 | 52.4% | 53.8% | 54.4% | 54.2% |
| 2018 | 52.2% | 54.4% | 53.2% | 53.7% |
| 2019 | 50.9% | 51.5% | 50.5% | 53.5% |
| 2020 | 49.1% | 50.0% | 48.6% | 50.1% |
| 2021 | 49.8% | 49.5% | 51.3% | 52.0% |
| 2022 | 51.4% | 50.4% | 51.2% | 51.2% |
| 2023 | 50.2% | 50.2% | 49.7% | 54.1% |
| 2024 | 51.7% | 50.9% | 51.0% | 50.5% |
| 2025 | 50.3% | 52.1% | 50.6% | 53.9% |
| 2026 | 52.4% | 51.0% | 51.2% | 50.4% |
| ALL | 51.4% | 52.0% | 51.7% | 53.5% |
| above 50% | 10 of 12 years | 11 of 12 | 10 of 12 | 12 of 12 |

- Both inputs are real: above 50% in almost every year. But the edge was much bigger in 2015 to 2018 (53 to 57%) than since 2019 (about 50 to 51%).
- 6 months is too little to learn from. Learning from everything before is better overall (53.5% against 51.7%) and never fell below 50%.
- 2015 and 2016 are Bitcoin only on this copy (the other coins start later).

### The same test on the Mac (2026-12-12): gold and forex

Right when ≥ 55% sure, all 12 years together (years above 50%):

| Market | Support / resistance | Candle patterns | Both | Both, learning from everything before July |
|---|---|---|---|---|
| GOLD | 50.1% (7 of 12) | 50.8% (7 of 12) | 50.8% (7 of 12) | 51.3% (8 of 12) |
| FOREX | 50.1% (6 of 12) | 50.3% (7 of 12) | 50.0% (7 of 12) | 50.0% (8 of 12) |
| CRYPTO (Mac) | 51.7% (10 of 12) | 52.9% (11 of 12) | 52.4% (10 of 12) | 54.5% (9 of 12) |

- GOLD: over 12 years the two inputs are close to a coin flip. Good years (2023 to 2025: 52 to 57%) are balanced by bad ones
  (2018, 2021, 2022: 48 to 49%). The 52 to 53% seen on 2025 and 2026 came in a good stretch, so it is not a steady edge.
- FOREX: a coin flip in every column. Support / resistance and candle patterns do not predict forex on 1h and 3h candles.
- CRYPTO: real edge, strong 2015 to 2018, weak since 2019.
- Meaning: for gold and forex, chart inputs alone are not enough. The gain has to come from other information (news, rates, positioning)
  or from only speaking on the few calls the model is very sure of.

### WHEN is it right? (Mac, 2026-12-12, `python -m research.half_years --sure`, 12 years, studies everything before July)

- GOLD: no strong pocket. All calls 50.6%; ≥ 55% sure 51.3% (8 of 12 years); ≥ 60% 52.1% (9 of 12); ≥ 65% 51.8%; ≥ 70% 53.1% (6 of 12).
  By look-ahead (≥ 55% sure): 1h n5 51.6% (10 of 12), 1h h6 52.6% (9 of 12), 3h h6 54.2% (664 calls, 9 of 12), the rest 50 to 52%.
  A small lean toward the longer look-ahead, nothing more.
- FOREX: 50% in every row and column. No pocket anywhere.
- CRYPTO: all calls 51.7%, ≥ 55% sure 54.5%. More sure was better up to 2017 (58 to 70%) and is NOT better since 2018.
  By look-ahead every row is 53 to 56%; 1h h6 is the steadiest (above 50% in 11 of 12 years).

Conclusion: for gold and forex the chart-only model has nothing reliable to show, however the calls are sorted. Next for gold:
information from outside the chart (US yields, real yields, the dollar index, market fear, inflation days).

## App model changed · 2026-12-11 · crypto, 1h and 3h (Rahul trained it on the Mac)

`python -m research.simple_model --train --only long --markets BTC ETH SOL XRP --since 2017-09-01 --extra roc_12`
39 inputs (support / resistance + candle patterns + roc_12), learning from Sep 2017 on, 1,186,175 examples.
On 2026: right when ≥ 55% sure 55.7% of 5,830 (1h 55.3% of 4,243, 3h 56.8% of 1,587). One training run, so expect the true level
near the tested average of about 54.6%. Gold, forex and the short candles are unchanged.

## Day 6 · 2026-12-11 · models, chart patterns, candle patterns, news

### Mac scoreboard since yesterday (2026-12-11 11:41 PST): the day 5 items on all markets
- Models, GOLD: **careful gradient boosting 56.2% / 54.5% against 53.3% / 52.1% now, 4 of 4 runs on both years** (834 confident
  calls in 2026 against 2,717). 5 boostings averaged 53.9% / 52.3% (2 of 4, 2 of 4): no real difference.
- Models, FOREX: careful boosting 52.5% / 58.8% (1 of 4 on 2025, 4 of 4 on 2026; 346 calls): 2026 only. Averaged 51.5% / 55.4%: no.
- Models, CRYPTO (Mac): careful boosting 50.6% / 50.6% (worse on 2025). Averaged 53.1% / 50.0%: no real difference.
- Inputs, GOLD: abcd_harmonic +1.02 / −0.43, news_times −0.17 / −0.22, candles_rare_5 −0.05 / −1.39: no real difference.
- Inputs, FOREX: news_times +0.18 / +2.25 (2 of 6, 5 of 6), abcd_harmonic −1.20 / +1.93, candles_rare_5 −0.60 / −0.33: no real difference.
- Inputs, CRYPTO (Mac): abcd_harmonic +0.01 / +1.55, candles_rare_5 −0.22 / −0.05, news_times −0.51 / +0.19: no real difference.

Both models that beat gold's current one (random forest, careful boosting) make far fewer confident calls. "Right when ≥ 55% sure"
flatters a shy model, because its sure calls are a pickier set. So today adds a fair test (test C in research/model_choice.py):
every model is scored on the same number of calls, its own most-sure 10% and 25%.

### 1. Models
| Model | Where from | Crypto (cloud) | Gold / forex |
|---|---|---|---|
| forest + careful boosting blend (the two gold winners, probabilities averaged) | soft-voting ensembles, standard practice | when ≥ 55% sure: 54.4% / 54.6% against 53.9% / 53.9%, 4 of 4 both years, but on fewer calls (3,230 against 6,987). In the fair test it is NOT better: 53.3% / 52.1% against 53.0% / 52.7% on the most-sure 10% (2 of 4, 1 of 4) | waiting for the Mac |
| fair comparison, same number of calls (test C) | calibration / coverage: compare models at equal coverage, not at a fixed probability | on the same number of calls every model is about equal: now 53.0% / 52.7%, random forest 53.3% / 52.2%, extra trees 53.6% / 52.8%, careful boosting 53.1% / 51.8%. So on crypto the wins in test A came from being pickier, not from being better | waiting for the Mac |

### 2. Chart patterns
| Pattern | Where from | Crypto 2025 | Crypto 2026 | Gold / forex |
|---|---|---|---|---|
| quasimodo (over and under: higher high then lower low, sell zone at the old high; mirror for buys) | price-action / harmonic pattern scanners (TradingView open scripts) | +0.51 (5 runs) | −0.53: no real difference | waiting for the Mac |

### 3. Candle patterns
| Pattern | Where from | Crypto 2025 | Crypto 2026 | Gold / forex |
|---|---|---|---|---|
| candles_price_action_3 (key reversal, pin bar at a 10-candle extreme, railroad tracks) | price-action trading literature; candlestick backtest rankings (Quantified Strategies) | −0.62 | −1.41: worse | waiting for the Mac |

### 4. News
Tried to fetch the official calendars (Fed rate decisions, US inflation release days) to check yesterday's dates and add inflation.
Rahul allowed federalreserve.gov and bls.gov. All 95 rate-decision dates in `news_times` (2015 to 2026) now match the Fed's
official calendar. bls.gov still refuses automated readers (error 403), so inflation (CPI) release days are not in yet: next news step
is another source for them. No new news input today.

## Mac scoreboard · 2026-12-10 15:39 PST (automatic tester, first round)

Kinds of model, 4 runs, right when ≥ 55% sure (2025 / 2026):
- GOLD: **random forest 56.3% / 55.4% against 53.3% / 52.1% now: better in 4 of 4 runs on BOTH years** (1,101 confident calls in 2026
  against 2,717). Extra trees 53.8% / 60.0% but only 286 calls and 2 of 4 on 2025. Logistic regression and neural network worse.
  First thing that has improved gold. Needs more runs before it is trusted.
- FOREX: nothing beats the model now (logistic regression and extra trees make almost no confident calls).
- CRYPTO (Mac): random forest 53.1% / 51.3% against 52.7% / 50.5% (3 of 4, 4 of 4). On the cloud copy it was worse, so not settled.

Inputs newly tested on the Mac (points on 2025 / 2026):
- CRYPTO: trend_or_chop ✅ (+1.04, 6 of 6 / +1.77, 6 of 6), pivot_points ✅ (+0.28, 5 of 6 / +2.04, 6 of 6). On the cloud copy both
  were "no real difference", so they help only on the Mac's longer history. multi_day_momentum, market_structure, realized_variance,
  order_block: no real difference.
- GOLD: realized_variance +2.10 / −0.21, pivot_points +0.67 / −0.33, trend_or_chop +0.76 / −0.75, market_structure, order_block:
  no real difference. multi_day_momentum worse.
- FOREX: nothing new helps.
- Day 5 items (careful boosting, averaged boosting, abcd_harmonic, candles_rare_5, news_times) were pushed after this round started:
  the Mac tests them in its next round.

## Day 5 · 2026-12-10 · Rahul's agenda: models, chart patterns, candle patterns, news

Gold and forex: waiting for the automatic tester on the Mac (no docs/LAB_RESULTS.md had arrived yet).

### 1. Models
| Model | Where from | Crypto 2025 | Crypto 2026 | Gold / forex |
|---|---|---|---|---|
| careful gradient boosting (small trees, slow learning, strong smoothing) | papers on regularised boosting for noisy financial data (Agapitos 2018; LightGBM return-direction study, SBFC 2023) | 54.9% vs 53.9% now (3 of 4) | 54.1% vs 53.9% (2 of 4): no real difference | waiting for the Mac |
| 5 gradient boostings averaged (each on a different 60% of examples) | bagging, the standard way to cut luck between training runs | 54.4% vs 53.9% (3 of 4) | 53.5% vs 53.9% (1 of 4): no real difference | waiting for the Mac |

### 2. Chart patterns
| Pattern | Where from | Crypto 2025 | Crypto 2026 | Gold / forex |
|---|---|---|---|---|
| abcd_harmonic (AB=CD: two equal legs, pull-back 0.382 to 0.886) | harmonic-pattern scanners built on zigzag swings (TradingView open scripts; HKUST harmonic-pattern study) | −1.16 (0 of 3) | −0.58 (0 of 3): worse | waiting for the Mac |

### 3. Candle patterns
| Pattern | Where from | Crypto 2025 | Crypto 2026 | Gold / forex |
|---|---|---|---|---|
| candles_rare_5 (three-line strike, abandoned baby, belt hold, tasuki gap, counterattack) | Bulkowski's candle rankings (three-line strike is his top reversal) | −0.36 (2 of 6) | −0.51 (1 of 6): no real difference | waiting for the Mac |

Abandoned baby and counterattack need price gaps, which crypto does not have, so on crypto they never fire. Gold and forex are the real test for them.

### 4. News
| Step | Where from | Crypto 2025 | Crypto 2026 | Gold / forex |
|---|---|---|---|---|
| news_times: hours until / since the next scheduled US rate decision and jobs report, and the move since it | studies of gold around Fed and jobs / inflation releases (Awartani, Hussain, Virk 2024; Christie-David et al.) | −1.60 (0 of 3) | −1.38 (0 of 3): worse | waiting for the Mac |

Rate-decision dates were typed from memory and must be checked against the Fed's calendar. Inflation (CPI) dates are not in yet:
their days change every month, so they need a real calendar file. That is the next news step.

## Day 4 · 2026-12-09 · four ideas · crypto, 1h and 3h, 6 runs (cloud)

| Idea | Where from | Crypto 2025 | Crypto 2026 | Result |
|---|---|---|---|---|
| trend_or_chop | Kaufman efficiency ratio (LuxAlgo), choppiness index | +0.82 (5 of 6) | −0.60 (2 of 6) | no real difference (good 2025 only) |
| pivot_points | classic floor pivots | −0.24 (2 of 6) | −0.72 (1 of 6) | no real difference |
| market_structure | swing highs / lows, break of structure | −0.35 (2 of 6) | −1.23 (1 of 6) | no real difference |
| order_block | "smart money" order blocks | −1.05 (0 of 6) | −0.61 (1 of 6) | worse |

None passed on crypto.

### History test (cloud, crypto, two-input model, 4 runs, 2026 exam to 9 Nov)

Learning from everything (back to 2015): 53.2% / 52.4% · only since Sep 2017: **55.0% / 53.9%** · only since Jan 2020:
53.9% / 51.4%. Dropping the pre-2017 candles helped on both years here. The Mac holds two extra early years of ETH
and XRP (from 2015), which may be why its two-input crypto model is weaker; to be confirmed with
`python -m research.history_test` on the Mac.

**Mac result (same test):** everything 52.8% / 49.9% · only since Sep 2017 **55.5% / 53.3%** · only since Jan 2020
53.9% / 51.4%. Both computers agree: leaving out the pre-September-2017 candles lifts the crypto model by about
2 to 3 points, and the two computers then give nearly the same numbers. Waiting for Rahul's decision to retrain.

## Day 3 · 2026-12-08 · four ideas · crypto, 1h and 3h, 6 runs (cloud)

| Idea | Where from | Crypto 2025 | Crypto 2026 | Result |
|---|---|---|---|---|
| buy_sell_pressure | taker-buy share of volume (arXiv 2411.06327 on flows) | +1.52 (5 of 6) | −0.45 (2 of 6) | no real difference (good 2025 only) |
| realized_variance | Lee and Wang, JFQA 2024 | −0.27 (2 of 6) | −0.43 (2 of 6) | no real difference |
| multi_day_momentum | crypto trend factor literature | −0.26 (0 of 3) | −0.59 (0 of 3) | worse, stopped early |
| futures_positions | open interest, long/short ratios, funding | −1.15 (0 of 3) | −0.63 (0 of 3) | worse, stopped early |

None passed on crypto on the cloud data (where the two-input model already scores 53.7% on 2026).

## Rahul's plan, round 1 · every input of the old model, one at a time, on top of the two inputs · Mac, 6 runs

About 110 inputs per market. By pure luck about 1 in 100 would pass, so one or two passes mean nothing.

- **Crypto: 24 passed** (far more than luck). Best: fear_greed_chg7 (+1.13 / +3.88), heikin_ashi (+1.00 / +2.30),
  bb_pos (+0.88 / +2.22), ret_16 (+0.84 / +2.04), slope_ema50, rsi_50, williams_r, regression_slope, roc_12, macd_hist,
  rsi_6, ret_8, dist_day_high, slope_ema9, x4_ret4, ret_2, day_pos, macd_signal, dist_ema50, asian_range_london,
  ema_21_50, prev_day_break, supertrend, x4_slope21. Mostly momentum / trend, plus the fear & greed change.
- **Gold: 3 passed** (ret_16 +1.61 / +1.18, x4_ret4 +1.10 / +0.17, vol_regime +0.27 / +0.49): close to luck level.
- **Forex: 1 passed** (dist_ema200 +1.57 / +1.05): luck level.

Round 2 (the winners together, 12 runs, Mac):

- **Crypto, 24 winners together: ✅ +1.15 on 2025, +2.20 on 2026, better in 12 of 12 runs on both years.**
  Model 52.8% → about 54.0% on 2025, 50.5% → about 52.7% on 2026.
- **Gold, 3 winners together:** +1.15 on 2025 (9 of 12), −0.61 on 2026 (4 of 12) → no real difference.
- **Forex:** only one input passed round 1, nothing to combine.

Caution: the 24 were picked using 2025 and 2026, so round 2 on the same years flatters them a little. An
independent check on the cloud's separate crypto data was run:

- **Cloud check, 23 of the 24 together (no fear & greed data there): ❌ −0.49 on 2025, −1.30 on 2026, worse in all
  3 runs, stopped early.** On the cloud the two-input model already scores 53.4% / 53.7%; with the 23 inputs it
  drops to about 52.9% / 52.4%, which is about where the Mac lands WITH them (54.0% / 52.7%). So the gain did not
  repeat on different crypto data. The two computers hold different crypto history; that has to be understood first.
  Not in the app's model.

## Day 2 · 2026-12-07 · four ideas found online · crypto, 1h and 3h, 6 runs (cloud)

| Idea | Where from | Crypto 2025 | Crypto 2026 | Result |
|---|---|---|---|---|
| vwap_distance | arXiv 2412.03167 (Numin), arXiv 2509.16137 | +0.74 (4 of 6) | +0.43 (5 of 6) | no real difference (closest) |
| macd | arXiv 2412.03167 (Numin) | −0.06 (4 of 6) | +0.38 (4 of 6) | no real difference |
| liquidity_sweep | TradingView "Sweep & Reverse", forexhustler.com | +0.14 (4 of 6) | −0.19 (2 of 6) | no real difference |
| narrow_range (NR7 / NR4 / inside bar) | LuxAlgo, therighttrader.com (Crabel) | +0.70 (5 of 6) | −1.42 (0 of 6) | no real difference (good 2025, bad 2026) |

None passed on crypto. Gold and forex: to be run on the Mac.

## Day 1 · first 13 ideas · 1h and 3h candles · run on the Mac, 6 runs each

Points better (+) or worse (−) than the model now, when it is at least 55% sure.

| Idea | Crypto 2025 / 2026 | Gold 2025 / 2026 | Forex 2025 / 2026 |
|---|---|---|---|
| bollinger | ✅ +0.52 / +2.59 | +1.56 / −2.78 | −0.11 / −2.18 |
| yesterday_levels | ✅ +0.39 / +2.43 | ❌ −1.37 / −2.64 | +0.65 / +1.91 |
| breakout_20 | ✅ +0.55 / +1.70 | −2.19 / −0.18 | −0.83 / −0.59 |
| candle_streak | ✅ +0.27 / +1.60 | ❌ −2.57 / −1.55 | +0.39 / +0.69 |
| candle_shape | ✅ +0.90 / +0.31 | +0.96 / −0.19 | +0.83 / +0.12 |
| trend_averages | +0.10 / +1.80 | −0.73 / −1.33 | +3.42 / −0.76 |
| rsi | +0.47 / +0.96 | ❌ −3.28 / −3.27 | +0.74 / +0.08 |
| price_gap | +0.20 / +0.79 | ❌ −1.11 / −1.93 | −0.50 / −0.47 |
| volume_spike | −0.22 / +0.21 | +2.39 / −0.46 | +0.40 / +2.42 |
| chart_new_8 | −0.46 / +0.28 | −1.23 / +0.95 | +0.79 / −0.20 |
| chart_12 | ❌ −0.33 / −0.62 | ❌ −0.60 / −0.71 | +0.44 / −0.41 |
| session | −1.20 / −0.16 | +0.80 / +0.63 | +2.63 / +1.14 |
| round_numbers | −0.90 / −0.55 | +1.34 / −2.46 | +0.64 / +0.17 |

Passed: five on crypto, none on gold, none on forex.

### The five crypto winners together · crypto · 12 runs (Mac)

`crypto_winners_5` (bollinger + yesterday_levels + breakout_20 + candle_streak + candle_shape, 25 inputs):
2025 **+0.42** points (better in 8 of 12 runs) · 2026 **+1.08** points (better in 10 of 12 runs) → ➖ just short of
the rule (needs 9 of 12 on both years). Together they give much less than the single results suggested (+2.6 for
bollinger alone on 2026), so part of the single gains was luck. Small gain, not put into the app's model.

## Combination search (crypto, 1h and 3h, learning from Sep 2017 on)

`python -m research.combine --pairs` on the Mac. The 24 inputs that passed round 1 were tried alone, in every pair
(276), built up step by step from four starting points, and as interactions.

- Only `roc_12` (price change over the last 12 candles) was kept. Nothing else helped on top of it on both years.
- Best pair without it: `macd_signal + heikin_ashi` (+0.36 / +1.63), worse than `roc_12` alone (+1.03 / +1.06) on 2025.
- Final check, 8 fresh runs: 2024 51.9% → 52.6% (5 of 8), 2025 54.5% → 56.1% (8 of 8), 2026 53.6% → 54.6% (7 of 8).
- Train the app model with it: `python -m research.simple_model --train --only long --markets BTC ETH SOL XRP --since 2017-09-01 --extra roc_12`

## Gold first (Rahul's priority)

- History test on gold (Mac, 4 runs): everything 53.0% / 52.3%, since Sep 2017 51.0% / 49.5%, since 2020 51.9% / 47.1%.
  Gold needs ALL its history. Leaving out old years hurts it (the opposite of crypto).
- New ideas made for gold, not yet tested (gold and forex history is only on the Mac):
  `dollar_strength` (the US dollar from EUR/USD, GBP/USD, USD/JPY) and `session_moves` (London / New York / Asia).
  Run: `python -m research.idea_lab --only gold --ideas dollar_strength session_moves`
- Result (Mac, 6 runs, 10 Dec 2026), points on 2025 / 2026:
  - GOLD: `dollar_strength` ❌ worse (−2.57 / −3.71, stopped after 3 runs). `session_moves` ➖ no real difference (+0.89 / −0.28).
  - FOREX: `dollar_strength` ➖ (−0.49 / −0.16). `session_moves` ➖ (+1.05 / −1.56).
  - CRYPTO: `session_moves` ✅ helps (+1.46, 6 of 6 / +1.32, 5 of 6). `dollar_strength` ➖ (+0.17 / +2.03: 2026 only).
  - Already tried: dollar_strength, session_moves.
