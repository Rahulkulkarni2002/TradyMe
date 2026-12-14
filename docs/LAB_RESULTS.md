# Idea lab scoreboard (written by the automatic tester)

Last update: 2026-12-13 23:46 PST. ✅ = better in most runs on BOTH 2025 and 2026.

## Kinds of model

```
🧠 MODEL CHOICE · GOLD

🧠 A · WHICH KIND OF MODEL · GOLD · GOLD · 1h, 3h · right when ≥ 55% sure · 4 runs
                                     2025                      2026                      better than now (runs)            confident calls in 2026
   gradient boosting (now)           53.3%  (52.0 – 55.7)      52.1%  (50.8 – 52.8)      —                                 2,717
   logistic regression               49.9%  (48.6 – 51.9)      46.5%  (40.7 – 50.8)      2025: 0 of 4 · 2026: 1 of 4       306
   random forest                     56.3%  (55.4 – 57.1)      55.4%  (53.7 – 56.8)      2025: 4 of 4 · 2026: 4 of 4       1,101
   extra trees                       53.8%  (44.3 – 60.2)      60.0%  (56.3 – 64.6)      2025: 2 of 4 · 2026: 4 of 4       286
   neural network                    50.4%  (49.5 – 51.1)      49.4%  (48.0 – 50.7)      2025: 0 of 4 · 2026: 0 of 4       13,065
   careful gradient boosting         56.2%  (53.1 – 57.7)      54.5%  (53.7 – 56.3)      2025: 4 of 4 · 2026: 4 of 4       834
   5 gradient boostings averaged     53.9%  (53.1 – 55.1)      52.3%  (50.2 – 54.5)      2025: 2 of 4 · 2026: 2 of 4       2,121
   forest + careful boosting blend   59.0%  (56.1 – 60.2)      56.8%  (55.8 – 58.0)      2025: 4 of 4 · 2026: 4 of 4       703
   careful extra trees               57.3%  (53.4 – 59.2)      56.4%  (54.2 – 58.9)      2025: 4 of 4 · 2026: 4 of 4       715

   average (lowest – highest). A change is only real if it is better in most runs on BOTH years.

🧠 MODEL CHOICE · FOREX

🧠 A · WHICH KIND OF MODEL · FOREX · EURUSD, GBPUSD, USDJPY · 1h, 3h · right when ≥ 55% sure · 4 runs
                                     2025                      2026                      better than now (runs)            confident calls in 2026
   gradient boosting (now)           51.8%  (48.9 – 53.5)      53.0%  (51.8 – 54.8)      —                                 2,193
   logistic regression               43.5%  (0.0 – 66.7)       62.6%  (50.0 – 72.4)      2025: 2 of 4 · 2026: 3 of 4       20
   random forest                     50.6%  (48.5 – 53.6)      51.1%  (46.7 – 53.0)      2025: 1 of 4 · 2026: 1 of 4       568
   extra trees                       44.3%  (27.3 – 50.0)      49.8%  (37.5 – 61.5)      2025: 1 of 4 · 2026: 2 of 4       14
   neural network                    50.5%  (50.3 – 50.6)      50.6%  (50.4 – 51.0)      2025: 1 of 4 · 2026: 0 of 4       23,915
   careful gradient boosting         52.5%  (48.0 – 63.5)      58.8%  (57.1 – 61.3)      2025: 1 of 4 · 2026: 4 of 4       346
   5 gradient boostings averaged     51.5%  (46.6 – 55.4)      55.4%  (53.9 – 58.4)      2025: 2 of 4 · 2026: 3 of 4       1,243
   forest + careful boosting blend   42.5%  (30.0 – 55.3)      54.2%  (45.0 – 64.6)      2025: 1 of 4 · 2026: 2 of 4       147
   careful extra trees               51.6%  (44.8 – 57.4)      53.4%  (47.7 – 58.3)      2025: 3 of 4 · 2026: 2 of 4       150

   average (lowest – highest). A change is only real if it is better in most runs on BOTH years.

🧠 MODEL CHOICE · CRYPTO

🧠 A · WHICH KIND OF MODEL · CRYPTO · BTC, ETH, SOL, XRP · 1h, 3h · right when ≥ 55% sure · 4 runs
                                     2025                      2026                      better than now (runs)            confident calls in 2026
   gradient boosting (now)           52.7%  (51.9 – 53.7)      50.5%  (50.1 – 50.7)      —                                 7,243
   logistic regression               52.2%  (50.8 – 53.0)      47.7%  (47.3 – 48.1)      2025: 1 of 4 · 2026: 0 of 4       2,378
   random forest                     53.1%  (53.0 – 53.3)      51.3%  (50.9 – 52.2)      2025: 3 of 4 · 2026: 4 of 4       8,638
   extra trees                       51.7%  (50.4 – 52.6)      52.1%  (51.6 – 52.3)      2025: 0 of 4 · 2026: 4 of 4       3,945
   neural network                    51.1%  (50.4 – 51.6)      51.6%  (50.9 – 52.4)      2025: 0 of 4 · 2026: 4 of 4       40,567
   careful gradient boosting         50.6%  (49.9 – 51.2)      50.6%  (49.4 – 52.7)      2025: 0 of 4 · 2026: 1 of 4       2,571
   5 gradient boostings averaged     53.1%  (51.9 – 54.1)      50.0%  (49.3 – 50.6)      2025: 2 of 4 · 2026: 1 of 4       5,707
   forest + careful boosting blend   52.0%  (51.6 – 52.4)      51.0%  (50.8 – 51.3)      2025: 1 of 4 · 2026: 4 of 4       3,782
   careful extra trees               53.6%  (53.4 – 53.8)      51.8%  (50.9 – 52.3)      2025: 4 of 4 · 2026: 4 of 4       8,082

   average (lowest – highest). A change is only real if it is better in most runs on BOTH years.
🧠 MODEL CHOICE · GOLD

🧠 C · THE FAIR COMPARISON · GOLD · GOLD · 1h, 3h · every model scored on the SAME number of calls · 4 runs
                                     most-sure 10% · 2025    most-sure 10% · 2026    most-sure 25% · 2025    most-sure 25% · 2026    better than now at 10% (runs)
   gradient boosting (now)           54.3%  (52.1 – 56.8)    53.0%  (52.3 – 53.3)    52.8%  (52.6 – 53.1)    50.7%  (50.0 – 51.3)    —
   random forest                     55.9%  (54.7 – 56.6)    52.1%  (50.5 – 54.8)    53.5%  (52.9 – 54.3)    49.3%  (48.2 – 50.2)    2025: 2 of 4 · 2026: 1 of 4
   extra trees                       56.2%  (55.6 – 57.0)    53.8%  (52.6 – 55.0)    53.5%  (53.3 – 53.9)    50.6%  (50.3 – 51.5)    2025: 3 of 4 · 2026: 3 of 4
   careful gradient boosting         55.5%  (53.3 – 57.1)    51.6%  (50.7 – 53.0)    53.3%  (51.7 – 54.4)    49.6%  (49.3 – 50.0)    2025: 3 of 4 · 2026: 0 of 4
   forest + careful boosting blend   56.7%  (55.1 – 57.8)    53.0%  (52.2 – 53.8)    54.0%  (52.9 – 54.7)    49.3%  (48.6 – 49.9)    2025: 4 of 4 · 2026: 2 of 4
   careful extra trees               54.9%  (53.1 – 57.2)    53.2%  (51.0 – 54.7)    53.1%  (52.7 – 54.0)    50.5%  (49.9 – 51.3)    2025: 1 of 4 · 2026: 3 of 4

   average (lowest – highest). A change is only real if it is better in most runs on BOTH years.

🧠 MODEL CHOICE · FOREX

🧠 C · THE FAIR COMPARISON · FOREX · EURUSD, GBPUSD, USDJPY · 1h, 3h · every model scored on the SAME number of calls · 4 runs
                                     most-sure 10% · 2025    most-sure 10% · 2026    most-sure 25% · 2025    most-sure 25% · 2026    better than now at 10% (runs)
   gradient boosting (now)           51.0%  (50.5 – 51.5)    51.1%  (49.6 – 52.0)    50.3%  (49.6 – 51.0)    50.8%  (49.6 – 51.6)    —
   random forest                     49.7%  (49.4 – 50.4)    51.3%  (50.8 – 52.5)    50.0%  (49.9 – 50.3)    51.1%  (50.9 – 51.5)    2025: 0 of 4 · 2026: 2 of 4
   extra trees                       50.5%  (49.8 – 51.1)    53.3%  (52.7 – 54.1)    50.2%  (49.9 – 50.4)    52.0%  (51.1 – 52.6)    2025: 0 of 4 · 2026: 4 of 4
   careful gradient boosting         51.6%  (50.4 – 52.7)    52.1%  (50.6 – 53.1)    50.5%  (49.7 – 51.5)    51.6%  (50.7 – 51.9)    2025: 3 of 4 · 2026: 4 of 4
   forest + careful boosting blend   51.1%  (50.2 – 51.4)    51.8%  (51.2 – 52.8)    50.3%  (50.0 – 50.7)    51.2%  (50.7 – 52.1)    2025: 2 of 4 · 2026: 3 of 4
   careful extra trees               50.3%  (49.8 – 51.0)    53.0%  (52.3 – 53.5)    49.9%  (49.7 – 50.1)    51.5%  (51.0 – 51.9)    2025: 0 of 4 · 2026: 4 of 4

   average (lowest – highest). A change is only real if it is better in most runs on BOTH years.

🧠 MODEL CHOICE · CRYPTO

🧠 C · THE FAIR COMPARISON · CRYPTO · BTC, ETH, SOL, XRP · 1h, 3h · every model scored on the SAME number of calls · 4 runs
                                     most-sure 10% · 2025    most-sure 10% · 2026    most-sure 25% · 2025    most-sure 25% · 2026    better than now at 10% (runs)
   gradient boosting (now)           53.1%  (52.4 – 53.6)    51.0%  (50.2 – 51.5)    52.9%  (52.8 – 53.1)    51.3%  (51.0 – 51.7)    —
   random forest                     53.1%  (52.6 – 53.3)    51.3%  (51.1 – 51.6)    52.4%  (52.3 – 52.6)    51.8%  (51.7 – 52.0)    2025: 2 of 4 · 2026: 3 of 4
   extra trees                       53.8%  (53.3 – 54.2)    51.7%  (51.4 – 51.8)    53.2%  (53.0 – 53.3)    51.9%  (51.5 – 52.1)    2025: 3 of 4 · 2026: 4 of 4
   careful gradient boosting         53.0%  (52.7 – 53.2)    50.4%  (50.1 – 50.8)    52.8%  (52.5 – 53.0)    51.0%  (50.8 – 51.2)    2025: 1 of 4 · 2026: 1 of 4
   forest + careful boosting blend   53.4%  (53.3 – 53.5)    50.9%  (50.6 – 51.3)    52.8%  (52.6 – 53.0)    51.5%  (51.4 – 51.5)    2025: 2 of 4 · 2026: 2 of 4
   careful extra trees               53.9%  (53.7 – 54.1)    52.0%  (51.6 – 52.2)    53.2%  (53.1 – 53.3)    51.8%  (51.4 – 52.2)    2025: 4 of 4 · 2026: 4 of 4

   average (lowest – highest). A change is only real if it is better in most runs on BOTH years.
```

## Inputs (patterns, candle patterns, news, other ideas)

```
🏆 SCOREBOARD · CRYPTO · 1h, 3h · the model now: 52.8% on 2025, 50.5% on 2026
   idea                        result                  2025 (points, runs better)    2026 (points, runs better)    
   bollinger                   ✅ HELPS                 +0.52   5 of 6                +2.59   6 of 6                
   yesterday_levels            ✅ HELPS                 +0.39   5 of 6                +2.43   6 of 6                
   trend_or_chop               ✅ HELPS                 +1.04   6 of 6                +1.77   6 of 6                
   session_moves               ✅ HELPS                 +1.46   6 of 6                +1.32   5 of 6                
   vwap_distance               ➖ no real difference    +0.42   3 of 6                +2.25   6 of 6                
   macd                        ➖ no real difference    -0.40   2 of 6                +2.82   6 of 6                
   pivot_points                ✅ HELPS                 +0.28   5 of 6                +2.04   6 of 6                
   breakout_20                 ✅ HELPS                 +0.55   5 of 6                +1.70   5 of 6                
   dollar_strength             ➖ no real difference    +0.17   4 of 6                +2.03   6 of 6                
   trend_averages              ➖ no real difference    +0.10   4 of 6                +1.80   5 of 6                
   candle_streak               ✅ HELPS                 +0.27   5 of 6                +1.60   6 of 6                
   multi_day_momentum          ➖ no real difference    +0.80   5 of 6                +0.99   4 of 6                
   market_structure            ➖ no real difference    +0.33   4 of 6                +1.42   6 of 6                
   abcd_harmonic               ➖ no real difference    +0.01   3 of 6                +1.55   5 of 6                
   crypto_winners_5            ➖ no real difference    +0.42   8 of 12               +1.08   10 of 12              
   three_drives                ➖ no real difference    +0.94   6 of 6                +0.49   4 of 6                
   rsi                         ➖ no real difference    +0.47   4 of 6                +0.96   5 of 6                
   candle_shape                ✅ HELPS                 +0.90   6 of 6                +0.31   5 of 6                
   price_gap                   ➖ no real difference    +0.20   3 of 6                +0.79   6 of 6                
   realized_variance           ➖ no real difference    +0.04   4 of 6                +0.68   5 of 6                
   quasimodo                   ➖ no real difference    +0.13   5 of 6                -0.03   2 of 6                
   volume_spike                ➖ no real difference    -0.22   3 of 6                +0.21   4 of 6                
   narrow_range                ➖ no real difference    -0.39   1 of 6                +0.22   5 of 6                
   candles_trap_2              ➖ no real difference    -0.14   1 of 6                -0.03   5 of 6                
   chart_new_8                 ➖ no real difference    -0.46   2 of 6                +0.28   4 of 6                
   candles_rare_5              ➖ no real difference    -0.22   2 of 6                -0.05   4 of 6                
   liquidity_sweep             ➖ no real difference    -0.18   2 of 6                -0.12   3 of 6                
   news_times                  ➖ no real difference    -0.51   0 of 6                +0.19   4 of 6                
   candles_price_action_3      ➖ no real difference    -0.05   3 of 6                -0.27   2 of 6                
   chart_12                    ❌ worse                 -0.33   1 of 6                -0.62   1 of 6                
   session                     ➖ no real difference    -1.20   0 of 6                -0.16   3 of 6                
   round_numbers               ➖ no real difference    -0.90   2 of 6                -0.55   2 of 6                
   order_block                 ➖ no real difference    -1.76   0 of 6                -0.13   2 of 6                
   fear_greed_yesterday        ❌ worse                 -2.43   0 of 3                -1.54   0 of 3                

🏆 SCOREBOARD · GOLD · 1h, 3h · the model now: 53.6% on 2025, 52.2% on 2026
   idea                        result                  2025 (points, runs better)    2026 (points, runs better)    
   volume_spike                ➖ no real difference    +2.39   6 of 6                -0.46   3 of 6                
   realized_variance           ➖ no real difference    +2.10   6 of 6                -0.21   3 of 6                
   session                     ➖ no real difference    +0.80   5 of 6                +0.63   3 of 6                
   three_drives                ➖ no real difference    +0.44   4 of 6                +0.57   4 of 6                
   candle_shape                ➖ no real difference    +0.96   5 of 6                -0.19   3 of 6                
   quasimodo                   ➖ no real difference    +0.69   5 of 6                -0.06   3 of 6                
   crypto_winners_5            ➖ no real difference    +2.70   5 of 6                -2.09   0 of 6                
   session_moves               ➖ no real difference    +0.89   5 of 6                -0.28   2 of 6                
   abcd_harmonic               ➖ no real difference    +1.02   5 of 6                -0.43   2 of 6                
   pivot_points                ➖ no real difference    +0.67   5 of 6                -0.33   2 of 6                
   trend_or_chop               ➖ no real difference    +0.76   5 of 6                -0.75   2 of 6                
   candles_trap_2              ➖ no real difference    -0.29   3 of 6                +0.02   4 of 6                
   chart_new_8                 ➖ no real difference    -1.23   1 of 6                +0.95   5 of 6                
   narrow_range                ➖ no real difference    +1.59   5 of 6                -1.98   0 of 6                
   news_times                  ➖ no real difference    -0.17   4 of 6                -0.22   2 of 6                
   market_structure            ➖ no real difference    -0.07   2 of 6                -0.38   3 of 6                
   round_numbers               ➖ no real difference    +1.34   5 of 6                -2.46   1 of 6                
   bollinger                   ➖ no real difference    +1.56   5 of 6                -2.78   0 of 6                
   chart_12                    ❌ worse                 -0.60   0 of 3                -0.71   0 of 3                
   liquidity_sweep             ➖ no real difference    +0.71   3 of 6                -2.10   1 of 6                
   candles_rare_5              ➖ no real difference    -0.05   3 of 6                -1.39   0 of 6                
   candles_price_action_3      ➖ no real difference    -0.41   2 of 6                -1.40   1 of 6                
   trend_averages              ➖ no real difference    -0.73   2 of 6                -1.33   3 of 6                
   breakout_20                 ➖ no real difference    -2.19   1 of 6                -0.18   3 of 6                
   order_block                 ➖ no real difference    -2.00   1 of 6                -0.73   4 of 6                
   price_gap                   ❌ worse                 -1.11   1 of 6                -1.93   0 of 6                
   macd                        ➖ no real difference    -0.02   3 of 6                -3.45   0 of 6                
   fear_greed_yesterday        ❌ worse                 -2.18   1 of 6                -1.48   1 of 6                
   yesterday_levels            ❌ worse                 -1.37   0 of 3                -2.64   0 of 3                
   candle_streak               ❌ worse                 -2.57   0 of 3                -1.55   0 of 3                
   vwap_distance               ❌ worse                 -1.54   0 of 3                -3.24   0 of 3                
   dollar_strength             ❌ worse                 -2.57   0 of 3                -3.71   0 of 3                
   rsi                         ❌ worse                 -3.28   0 of 3                -3.27   0 of 3                
   multi_day_momentum          ❌ worse                 -4.10   0 of 3                -2.97   0 of 3                

🏆 SCOREBOARD · FOREX · 1h, 3h · the model now: 50.8% on 2025, 52.6% on 2026
   idea                        result                  2025 (points, runs better)    2026 (points, runs better)    
   session                     ➖ no real difference    +2.63   6 of 6                +1.14   3 of 6                
   trend_or_chop               ➖ no real difference    +1.26   3 of 6                +1.58   6 of 6                
   volume_spike                ➖ no real difference    +0.40   4 of 6                +2.42   6 of 6                
   trend_averages              ➖ no real difference    +3.42   6 of 6                -0.76   2 of 6                
   yesterday_levels            ➖ no real difference    +0.65   3 of 6                +1.91   5 of 6                
   crypto_winners_5            ✅ HELPS                 +1.61   5 of 6                +0.90   5 of 6                
   news_times                  ➖ no real difference    +0.18   2 of 6                +2.25   5 of 6                
   pivot_points                ➖ no real difference    +0.94   4 of 6                +0.86   3 of 6                
   three_drives                ✅ HELPS                 +1.01   5 of 6                +0.14   5 of 6                
   candles_price_action_3      ➖ no real difference    +0.26   4 of 6                +0.82   5 of 6                
   candle_streak               ➖ no real difference    +0.39   3 of 6                +0.69   4 of 6                
   vwap_distance               ➖ no real difference    -0.41   2 of 6                +1.39   5 of 6                
   candle_shape                ➖ no real difference    +0.83   4 of 6                +0.12   2 of 6                
   rsi                         ➖ no real difference    +0.74   4 of 6                +0.08   3 of 6                
   round_numbers               ➖ no real difference    +0.64   4 of 6                +0.17   4 of 6                
   abcd_harmonic               ➖ no real difference    -1.20   2 of 6                +1.93   5 of 6                
   multi_day_momentum          ➖ no real difference    +0.90   5 of 6                -0.21   3 of 6                
   chart_new_8                 ➖ no real difference    +0.79   4 of 6                -0.20   3 of 6                
   liquidity_sweep             ➖ no real difference    -0.49   1 of 6                +1.03   4 of 6                
   realized_variance           ➖ no real difference    -0.00   2 of 6                +0.23   2 of 6                
   chart_12                    ➖ no real difference    +0.44   3 of 6                -0.41   3 of 6                
   quasimodo                   ➖ no real difference    -0.78   2 of 6                +0.60   3 of 6                
   narrow_range                ➖ no real difference    +0.12   3 of 6                -0.46   2 of 6                
   session_moves               ➖ no real difference    +1.05   4 of 6                -1.56   2 of 6                
   candles_trap_2              ➖ no real difference    -1.02   1 of 6                +0.40   4 of 6                
   dollar_strength             ➖ no real difference    -0.49   2 of 6                -0.16   3 of 6                
   candles_rare_5              ➖ no real difference    -0.60   2 of 6                -0.33   2 of 6                
   macd                        ➖ no real difference    +0.77   3 of 6                -1.73   2 of 6                
   price_gap                   ➖ no real difference    -0.50   3 of 6                -0.47   1 of 6                
   market_structure            ➖ no real difference    -0.32   3 of 6                -1.06   2 of 6                
   breakout_20                 ➖ no real difference    -0.83   2 of 6                -0.59   2 of 6                
   fear_greed_yesterday        ➖ no real difference    -1.53   2 of 6                -0.48   2 of 6                
   bollinger                   ➖ no real difference    -0.11   3 of 6                -2.18   1 of 6                
   order_block                 ➖ no real difference    +0.58   3 of 6                -3.61   1 of 6                

   points = how much better (+) or worse (−) than the model now, when ≥ 55% sure. ✅ needs both years.
```
