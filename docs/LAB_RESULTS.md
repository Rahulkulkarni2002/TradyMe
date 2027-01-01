# Idea lab scoreboard (written by the automatic tester)

Last update: 2027-01-01 12:08 PST. ✅ = better in most runs on BOTH 2025 and 2026.

## Kinds of model

```
🧠 MODEL CHOICE · GOLD

🧠 A · WHICH KIND OF MODEL · GOLD · GOLD · 1h, 3h · right when ≥ 55% sure · 4 runs
                                                           2025                      2026                      better than now (runs)            confident calls in 2026
   gradient boosting (now)                                 53.3%  (52.0 – 55.7)      52.1%  (50.8 – 52.8)      —                                 2,717
   logistic regression                                     49.9%  (48.6 – 51.9)      46.5%  (40.7 – 50.8)      2025: 0 of 4 · 2026: 1 of 4       306
   random forest                                           56.3%  (55.4 – 57.1)      55.4%  (53.7 – 56.8)      2025: 4 of 4 · 2026: 4 of 4       1,101
   extra trees                                             53.8%  (44.3 – 60.2)      60.0%  (56.3 – 64.6)      2025: 2 of 4 · 2026: 4 of 4       286
   neural network                                          50.4%  (49.5 – 51.1)      49.4%  (48.0 – 50.7)      2025: 0 of 4 · 2026: 0 of 4       13,065
   careful gradient boosting                               56.2%  (53.1 – 57.7)      54.5%  (53.7 – 56.3)      2025: 4 of 4 · 2026: 4 of 4       834
   5 gradient boostings averaged                           53.9%  (53.1 – 55.1)      52.3%  (50.2 – 54.5)      2025: 2 of 4 · 2026: 2 of 4       2,121
   forest + careful boosting blend                         59.0%  (56.1 – 60.2)      56.8%  (55.8 – 58.0)      2025: 4 of 4 · 2026: 4 of 4       703
   careful extra trees                                     57.3%  (53.4 – 59.2)      56.4%  (54.2 – 58.9)      2025: 4 of 4 · 2026: 4 of 4       715
   second opinion (two models)                             52.6%  (52.0 – 53.2)      49.7%  (49.5 – 49.8)      2025: 1 of 4 · 2026: 0 of 4       5,411
   calibrated gradient boosting                            53.2%  (51.7 – 54.7)      51.1%  (49.3 – 52.1)      2025: 1 of 4 · 2026: 1 of 4       4,014
   similar past moments (nearest neighbours)               53.4%  (52.6 – 54.5)      50.1%  (49.0 – 52.0)      2025: 2 of 4 · 2026: 1 of 4       1,906
   additive boosting (no interactions)                     55.4%  (41.8 – 62.5)      59.4%  (55.4 – 65.9)      2025: 3 of 4 · 2026: 4 of 4       581
   curved border (kernel machine)                          55.4%  (53.9 – 57.2)      52.0%  (49.0 – 56.3)      2025: 4 of 4 · 2026: 2 of 4       455
   smooth additive curves (GAM)                            48.5%  (46.8 – 51.1)      55.5%  (52.5 – 58.2)      2025: 0 of 4 · 2026: 3 of 4       739
   extra trees + boosting blend                            56.4%  (54.3 – 59.3)      55.0%  (52.0 – 57.5)      2025: 4 of 4 · 2026: 3 of 4       1,309
   stacking (three models, learned weights)                52.0%  (50.7 – 52.9)      52.2%  (51.5 – 52.5)      2025: 0 of 4 · 2026: 2 of 4       3,597
   three-way blend (extra trees, boosting, additive)       56.9%  (53.6 – 59.1)      58.6%  (57.6 – 59.6)      2025: 4 of 4 · 2026: 4 of 4       741
   boosting on random halves of the inputs                 53.5%  (50.9 – 55.6)      53.6%  (51.8 – 57.9)      2025: 2 of 4 · 2026: 3 of 4       800
   shrinkage discriminant (LDA)                            50.1%  (48.5 – 51.8)      46.3%  (40.7 – 50.2)      2025: 0 of 4 · 2026: 0 of 4       306
   totally random trees                                    50.0%  (50.0 – 50.0)      50.0%  (50.0 – 50.0)      2025: 0 of 4 · 2026: 0 of 4       0
   extra trees + additive blend                            55.2%  (49.5 – 59.1)      65.6%  (62.2 – 69.1)      2025: 2 of 4 · 2026: 4 of 4       316
   naive Bayes (every input votes alone)                   52.6%  (52.2 – 52.8)      50.0%  (49.3 – 51.1)      2025: 2 of 4 · 2026: 0 of 4       13,195
   three families blend (trees, additive, straight line)   53.7%  (49.8 – 56.7)      60.3%  (56.9 – 66.5)      2025: 3 of 4 · 2026: 4 of 4       169

   average (lowest – highest). A change is only real if it is better in most runs on BOTH years.

🧠 MODEL CHOICE · FOREX

🧠 A · WHICH KIND OF MODEL · FOREX · EURUSD, GBPUSD, USDJPY · 1h, 3h · right when ≥ 55% sure · 4 runs
                                                           2025                      2026                      better than now (runs)            confident calls in 2026
   gradient boosting (now)                                 51.8%  (48.9 – 53.5)      53.0%  (51.8 – 54.8)      —                                 2,193
   logistic regression                                     43.5%  (0.0 – 66.7)       62.6%  (50.0 – 72.4)      2025: 2 of 4 · 2026: 3 of 4       20
   random forest                                           50.6%  (48.5 – 53.6)      51.1%  (46.7 – 53.0)      2025: 1 of 4 · 2026: 1 of 4       568
   extra trees                                             44.3%  (27.3 – 50.0)      49.8%  (37.5 – 61.5)      2025: 1 of 4 · 2026: 2 of 4       14
   neural network                                          50.5%  (50.3 – 50.6)      50.6%  (50.4 – 51.0)      2025: 1 of 4 · 2026: 0 of 4       23,915
   careful gradient boosting                               52.5%  (48.0 – 63.5)      58.8%  (57.1 – 61.3)      2025: 1 of 4 · 2026: 4 of 4       346
   5 gradient boostings averaged                           51.5%  (46.6 – 55.4)      55.4%  (53.9 – 58.4)      2025: 2 of 4 · 2026: 3 of 4       1,243
   forest + careful boosting blend                         42.5%  (30.0 – 55.3)      54.2%  (45.0 – 64.6)      2025: 1 of 4 · 2026: 2 of 4       147
   careful extra trees                                     51.6%  (44.8 – 57.4)      53.4%  (47.7 – 58.3)      2025: 3 of 4 · 2026: 2 of 4       150
   second opinion (two models)                             54.7%  (50.6 – 59.5)      53.3%  (51.8 – 55.3)      2025: 3 of 4 · 2026: 3 of 4       1,597
   calibrated gradient boosting                            52.2%  (50.0 – 54.0)      54.8%  (53.4 – 56.0)      2025: 3 of 4 · 2026: 4 of 4       649
   similar past moments (nearest neighbours)               50.8%  (50.0 – 51.4)      49.7%  (49.1 – 50.7)      2025: 1 of 4 · 2026: 0 of 4       2,011
   additive boosting (no interactions)                     36.3%  (0.0 – 50.0)       64.6%  (50.0 – 91.7)      2025: 0 of 4 · 2026: 2 of 4       11
   curved border (kernel machine)                          42.8%  (0.0 – 75.0)       49.0%  (46.2 – 50.0)      2025: 2 of 4 · 2026: 0 of 4       3
   smooth additive curves (GAM)                            57.3%  (48.7 – 75.0)      34.4%  (0.0 – 60.0)       2025: 2 of 4 · 2026: 1 of 4       10
   extra trees + boosting blend                            50.7%  (47.0 – 57.6)      57.8%  (53.3 – 62.2)      2025: 1 of 4 · 2026: 3 of 4       614
   stacking (three models, learned weights)                52.1%  (47.9 – 56.7)      55.5%  (52.3 – 58.8)      2025: 1 of 4 · 2026: 3 of 4       816
   three-way blend (extra trees, boosting, additive)       52.5%  (45.7 – 62.8)      56.6%  (48.2 – 63.1)      2025: 2 of 4 · 2026: 3 of 4       192
   boosting on random halves of the inputs                 55.8%  (50.2 – 63.0)      58.1%  (55.6 – 60.1)      2025: 3 of 4 · 2026: 4 of 4       442
   shrinkage discriminant (LDA)                            40.2%  (0.0 – 60.9)       35.0%  (0.0 – 73.3)       2025: 1 of 4 · 2026: 2 of 4       20
   totally random trees                                    50.0%  (50.0 – 50.0)      50.0%  (50.0 – 50.0)      2025: 1 of 4 · 2026: 0 of 4       0
   extra trees + additive blend                            50.0%  (50.0 – 50.0)      62.5%  (50.0 – 100.0)     2025: 1 of 4 · 2026: 1 of 4       1
   naive Bayes (every input votes alone)                   49.9%  (49.8 – 50.1)      51.0%  (50.8 – 51.1)      2025: 1 of 4 · 2026: 0 of 4       24,721
   three families blend (trees, additive, straight line)   50.0%  (50.0 – 50.0)      50.0%  (50.0 – 50.0)      2025: 1 of 4 · 2026: 0 of 4       0

   average (lowest – highest). A change is only real if it is better in most runs on BOTH years.

🧠 MODEL CHOICE · CRYPTO

🧠 A · WHICH KIND OF MODEL · CRYPTO · BTC, ETH, SOL, XRP · 1h, 3h · right when ≥ 55% sure · 4 runs
                                                           2025                      2026                      better than now (runs)            confident calls in 2026
   gradient boosting (now)                                 52.7%  (51.9 – 53.7)      50.5%  (50.1 – 50.7)      —                                 7,243
   logistic regression                                     52.2%  (50.8 – 53.0)      47.7%  (47.3 – 48.1)      2025: 1 of 4 · 2026: 0 of 4       2,378
   random forest                                           53.1%  (53.0 – 53.3)      51.3%  (50.9 – 52.2)      2025: 3 of 4 · 2026: 4 of 4       8,638
   extra trees                                             51.7%  (50.4 – 52.6)      52.1%  (51.6 – 52.3)      2025: 0 of 4 · 2026: 4 of 4       3,945
   neural network                                          51.1%  (50.4 – 51.6)      51.6%  (50.9 – 52.4)      2025: 0 of 4 · 2026: 4 of 4       40,567
   careful gradient boosting                               50.6%  (49.9 – 51.2)      50.6%  (49.4 – 52.7)      2025: 0 of 4 · 2026: 1 of 4       2,571
   5 gradient boostings averaged                           53.1%  (51.9 – 54.1)      50.0%  (49.3 – 50.6)      2025: 2 of 4 · 2026: 1 of 4       5,707
   forest + careful boosting blend                         52.0%  (51.6 – 52.4)      51.0%  (50.8 – 51.3)      2025: 1 of 4 · 2026: 4 of 4       3,782
   careful extra trees                                     53.6%  (53.4 – 53.8)      51.8%  (50.9 – 52.3)      2025: 4 of 4 · 2026: 4 of 4       8,082
   second opinion (two models)                             49.6%  (47.9 – 51.5)      50.4%  (49.6 – 51.3)      2025: 0 of 4 · 2026: 2 of 4       3,417
   calibrated gradient boosting                            51.2%  (47.0 – 54.8)      50.9%  (48.4 – 54.0)      2025: 2 of 4 · 2026: 2 of 4       2,038
   similar past moments (nearest neighbours)               49.9%  (49.2 – 50.7)      51.9%  (51.1 – 53.0)      2025: 0 of 4 · 2026: 4 of 4       5,857
   additive boosting (no interactions)                     49.6%  (47.2 – 52.9)      56.1%  (50.0 – 61.0)      2025: 1 of 4 · 2026: 3 of 4       199
   curved border (kernel machine)                          50.2%  (48.6 – 51.4)      51.6%  (43.9 – 59.8)      2025: 0 of 4 · 2026: 3 of 4       2,008
   smooth additive curves (GAM)                            52.3%  (51.2 – 53.7)      49.1%  (48.4 – 49.7)      2025: 1 of 4 · 2026: 0 of 4       3,260
   extra trees + boosting blend                            53.4%  (52.3 – 54.2)      51.3%  (51.2 – 51.4)      2025: 3 of 4 · 2026: 4 of 4       6,217
   stacking (three models, learned weights)                50.7%  (48.8 – 52.3)      50.0%  (48.6 – 51.0)      2025: 0 of 4 · 2026: 1 of 4       3,799
   three-way blend (extra trees, boosting, additive)       51.4%  (50.6 – 52.3)      50.0%  (49.2 – 50.9)      2025: 0 of 4 · 2026: 2 of 4       2,900
   boosting on random halves of the inputs                 54.0%  (52.8 – 55.3)      50.5%  (49.6 – 51.2)      2025: 3 of 4 · 2026: 2 of 4       1,575
   shrinkage discriminant (LDA)                            52.0%  (50.9 – 53.0)      47.7%  (47.2 – 48.3)      2025: 0 of 4 · 2026: 0 of 4       2,381
   totally random trees                                    50.0%  (50.0 – 50.0)      50.0%  (50.0 – 50.0)      2025: 0 of 4 · 2026: 0 of 4       0
   extra trees + additive blend                            49.7%  (49.0 – 50.4)      51.2%  (50.0 – 52.0)      2025: 0 of 4 · 2026: 3 of 4       1,839
   naive Bayes (every input votes alone)                   49.3%  (49.2 – 49.3)      48.8%  (48.7 – 48.8)      2025: 0 of 4 · 2026: 0 of 4       129,486
   three families blend (trees, additive, straight line)   48.7%  (47.4 – 49.7)      49.0%  (47.6 – 49.7)      2025: 0 of 4 · 2026: 0 of 4       1,492

   average (lowest – highest). A change is only real if it is better in most runs on BOTH years.
🧠 MODEL CHOICE · GOLD

🧠 C · THE FAIR COMPARISON · GOLD · GOLD · 1h, 3h · every model scored on the SAME number of calls · 4 runs
                                                           most-sure 10% · 2025    most-sure 10% · 2026    most-sure 25% · 2025    most-sure 25% · 2026    better than now at 10% (runs)
   gradient boosting (now)                                 54.3%  (52.1 – 56.8)    53.0%  (52.3 – 53.3)    52.8%  (52.6 – 53.1)    50.7%  (50.0 – 51.3)    —
   random forest                                           55.9%  (54.7 – 56.6)    52.1%  (50.5 – 54.8)    53.5%  (52.9 – 54.3)    49.3%  (48.2 – 50.2)    2025: 2 of 4 · 2026: 1 of 4
   extra trees                                             56.2%  (55.6 – 57.0)    53.8%  (52.6 – 55.0)    53.5%  (53.3 – 53.9)    50.6%  (50.3 – 51.5)    2025: 3 of 4 · 2026: 3 of 4
   careful gradient boosting                               55.5%  (53.3 – 57.1)    51.6%  (50.7 – 53.0)    53.3%  (51.7 – 54.4)    49.6%  (49.3 – 50.0)    2025: 3 of 4 · 2026: 0 of 4
   forest + careful boosting blend                         56.7%  (55.1 – 57.8)    53.0%  (52.2 – 53.8)    54.0%  (52.9 – 54.7)    49.3%  (48.6 – 49.9)    2025: 4 of 4 · 2026: 2 of 4
   careful extra trees                                     54.9%  (53.1 – 57.2)    53.2%  (51.0 – 54.7)    53.1%  (52.7 – 54.0)    50.5%  (49.9 – 51.3)    2025: 1 of 4 · 2026: 3 of 4
   second opinion (two models)                             53.1%  (51.0 – 55.8)    51.7%  (50.9 – 53.2)    52.5%  (51.6 – 53.5)    49.7%  (49.4 – 49.9)    2025: 1 of 4 · 2026: 1 of 4
   calibrated gradient boosting                            54.4%  (51.5 – 55.9)    51.9%  (50.4 – 52.8)    53.0%  (51.8 – 53.8)    50.1%  (48.0 – 51.1)    2025: 2 of 4 · 2026: 1 of 4
   similar past moments (nearest neighbours)               53.5%  (52.4 – 55.3)    50.1%  (49.4 – 51.6)    52.3%  (51.7 – 52.7)    49.5%  (48.0 – 50.6)    2025: 2 of 4 · 2026: 0 of 4
   additive boosting (no interactions)                     53.3%  (51.9 – 54.6)    56.1%  (54.1 – 57.0)    52.6%  (51.5 – 53.3)    52.0%  (51.2 – 52.6)    2025: 2 of 4 · 2026: 4 of 4
   curved border (kernel machine)                          53.8%  (52.7 – 54.3)    51.1%  (50.1 – 53.1)    51.7%  (51.5 – 51.9)    50.0%  (49.6 – 50.5)    2025: 1 of 4 · 2026: 1 of 4
   smooth additive curves (GAM)                            50.1%  (48.8 – 51.1)    52.8%  (52.2 – 53.2)    51.1%  (50.5 – 52.5)    50.3%  (50.1 – 50.7)    2025: 0 of 4 · 2026: 2 of 4
   extra trees + boosting blend                            55.7%  (53.9 – 57.3)    54.1%  (53.6 – 54.5)    53.6%  (53.4 – 54.1)    50.7%  (50.1 – 51.2)    2025: 4 of 4 · 2026: 4 of 4
   stacking (three models, learned weights)                53.4%  (51.9 – 55.4)    52.8%  (51.0 – 53.9)    52.2%  (51.3 – 52.6)    51.0%  (50.4 – 51.7)    2025: 1 of 4 · 2026: 2 of 4
   three-way blend (extra trees, boosting, additive)       56.3%  (55.5 – 57.8)    54.5%  (54.2 – 54.7)    53.6%  (53.3 – 53.9)    51.1%  (50.3 – 52.0)    2025: 4 of 4 · 2026: 4 of 4
   boosting on random halves of the inputs                 52.9%  (51.5 – 55.1)    52.1%  (51.6 – 52.6)    52.3%  (51.2 – 53.2)    50.4%  (49.7 – 51.0)    2025: 0 of 4 · 2026: 0 of 4
   shrinkage discriminant (LDA)                            53.9%  (51.6 – 56.1)    53.3%  (52.5 – 54.3)    54.0%  (52.5 – 54.6)    52.4%  (52.0 – 53.0)    2025: 2 of 4 · 2026: 2 of 4
   totally random trees                                    54.5%  (51.6 – 58.2)    53.7%  (52.2 – 55.5)    53.5%  (51.6 – 54.5)    51.4%  (49.8 – 52.6)    2025: 2 of 4 · 2026: 3 of 4
   extra trees + additive blend                            56.2%  (54.5 – 57.5)    55.5%  (53.8 – 56.9)    53.5%  (52.5 – 54.2)    51.5%  (51.3 – 51.9)    2025: 4 of 4 · 2026: 4 of 4
   naive Bayes (every input votes alone)                   51.7%  (50.9 – 52.6)    49.8%  (49.2 – 50.6)    52.5%  (52.2 – 52.7)    50.8%  (50.2 – 52.0)    2025: 1 of 4 · 2026: 0 of 4
   three families blend (trees, additive, straight line)   56.1%  (54.5 – 57.6)    55.5%  (54.6 – 56.1)    53.9%  (52.9 – 54.7)    51.9%  (51.6 – 52.3)    2025: 4 of 4 · 2026: 4 of 4

   average (lowest – highest). A change is only real if it is better in most runs on BOTH years.

🧠 MODEL CHOICE · FOREX

🧠 C · THE FAIR COMPARISON · FOREX · EURUSD, GBPUSD, USDJPY · 1h, 3h · every model scored on the SAME number of calls · 4 runs
                                                           most-sure 10% · 2025    most-sure 10% · 2026    most-sure 25% · 2025    most-sure 25% · 2026    better than now at 10% (runs)
   gradient boosting (now)                                 51.0%  (50.5 – 51.5)    51.1%  (49.6 – 52.0)    50.3%  (49.6 – 51.0)    50.8%  (49.6 – 51.6)    —
   random forest                                           49.7%  (49.4 – 50.4)    51.3%  (50.8 – 52.5)    50.0%  (49.9 – 50.3)    51.1%  (50.9 – 51.5)    2025: 0 of 4 · 2026: 2 of 4
   extra trees                                             50.5%  (49.8 – 51.1)    53.3%  (52.7 – 54.1)    50.2%  (49.9 – 50.4)    52.0%  (51.1 – 52.6)    2025: 0 of 4 · 2026: 4 of 4
   careful gradient boosting                               51.6%  (50.4 – 52.7)    52.1%  (50.6 – 53.1)    50.5%  (49.7 – 51.5)    51.6%  (50.7 – 51.9)    2025: 3 of 4 · 2026: 4 of 4
   forest + careful boosting blend                         51.1%  (50.2 – 51.4)    51.8%  (51.2 – 52.8)    50.3%  (50.0 – 50.7)    51.2%  (50.7 – 52.1)    2025: 2 of 4 · 2026: 3 of 4
   careful extra trees                                     50.3%  (49.8 – 51.0)    53.0%  (52.3 – 53.5)    49.9%  (49.7 – 50.1)    51.5%  (51.0 – 51.9)    2025: 0 of 4 · 2026: 4 of 4
   second opinion (two models)                             51.4%  (51.0 – 51.9)    50.4%  (49.3 – 51.2)    50.6%  (50.2 – 50.9)    50.8%  (50.1 – 51.4)    2025: 3 of 4 · 2026: 0 of 4
   calibrated gradient boosting                            51.3%  (49.6 – 52.6)    51.0%  (50.4 – 51.4)    50.6%  (50.0 – 51.4)    50.8%  (50.1 – 51.8)    2025: 3 of 4 · 2026: 1 of 4
   similar past moments (nearest neighbours)               50.7%  (49.8 – 51.7)    50.4%  (49.0 – 51.2)    50.2%  (49.8 – 50.4)    51.0%  (50.3 – 51.5)    2025: 1 of 4 · 2026: 0 of 4
   additive boosting (no interactions)                     48.8%  (47.8 – 49.8)    50.3%  (48.5 – 52.3)    49.4%  (49.2 – 49.6)    50.8%  (49.8 – 51.3)    2025: 0 of 4 · 2026: 1 of 4
   curved border (kernel machine)                          48.5%  (47.7 – 49.7)    51.7%  (50.0 – 52.8)    49.6%  (49.0 – 50.0)    51.4%  (50.5 – 51.9)    2025: 0 of 4 · 2026: 3 of 4
   smooth additive curves (GAM)                            49.9%  (49.3 – 50.6)    51.9%  (50.3 – 53.1)    49.8%  (49.4 – 50.1)    52.1%  (51.2 – 52.8)    2025: 0 of 4 · 2026: 4 of 4
   extra trees + boosting blend                            50.9%  (50.3 – 51.8)    52.5%  (51.6 – 53.6)    50.5%  (50.0 – 50.6)    51.5%  (50.9 – 52.2)    2025: 2 of 4 · 2026: 4 of 4
   stacking (three models, learned weights)                51.0%  (50.6 – 51.2)    50.8%  (48.4 – 52.2)    50.4%  (49.5 – 51.2)    50.5%  (49.1 – 51.5)    2025: 2 of 4 · 2026: 2 of 4
   three-way blend (extra trees, boosting, additive)       50.8%  (49.9 – 51.5)    52.6%  (51.9 – 53.8)    50.4%  (50.2 – 50.6)    51.7%  (51.2 – 52.5)    2025: 1 of 4 · 2026: 4 of 4
   boosting on random halves of the inputs                 51.6%  (49.8 – 52.4)    52.3%  (51.5 – 52.9)    50.6%  (50.1 – 50.9)    50.6%  (50.4 – 50.7)    2025: 3 of 4 · 2026: 3 of 4
   shrinkage discriminant (LDA)                            50.1%  (50.0 – 50.4)    53.4%  (52.9 – 54.0)    50.1%  (49.6 – 50.6)    52.3%  (52.0 – 52.6)    2025: 0 of 4 · 2026: 4 of 4
   totally random trees                                    49.6%  (49.3 – 49.9)    53.0%  (52.3 – 53.8)    49.9%  (49.7 – 50.0)    52.1%  (51.6 – 52.5)    2025: 0 of 4 · 2026: 4 of 4
   extra trees + additive blend                            50.0%  (49.0 – 50.5)    53.4%  (52.9 – 53.9)    50.0%  (49.4 – 50.4)    51.7%  (51.0 – 52.6)    2025: 0 of 4 · 2026: 4 of 4
   naive Bayes (every input votes alone)                   49.8%  (49.5 – 50.1)    53.2%  (51.8 – 54.2)    50.4%  (50.1 – 50.5)    51.0%  (50.9 – 51.1)    2025: 0 of 4 · 2026: 4 of 4
   three families blend (trees, additive, straight line)   50.1%  (49.3 – 50.9)    54.2%  (53.2 – 55.1)    49.9%  (49.5 – 50.2)    52.4%  (51.8 – 53.0)    2025: 0 of 4 · 2026: 4 of 4

   average (lowest – highest). A change is only real if it is better in most runs on BOTH years.

🧠 MODEL CHOICE · CRYPTO

🧠 C · THE FAIR COMPARISON · CRYPTO · BTC, ETH, SOL, XRP · 1h, 3h · every model scored on the SAME number of calls · 4 runs
                                                           most-sure 10% · 2025    most-sure 10% · 2026    most-sure 25% · 2025    most-sure 25% · 2026    better than now at 10% (runs)
   gradient boosting (now)                                 53.1%  (52.4 – 53.6)    51.0%  (50.2 – 51.5)    52.9%  (52.8 – 53.1)    51.3%  (51.0 – 51.7)    —
   random forest                                           53.1%  (52.6 – 53.3)    51.3%  (51.1 – 51.6)    52.4%  (52.3 – 52.6)    51.8%  (51.7 – 52.0)    2025: 2 of 4 · 2026: 3 of 4
   extra trees                                             53.8%  (53.3 – 54.2)    51.7%  (51.4 – 51.8)    53.2%  (53.0 – 53.3)    51.9%  (51.5 – 52.1)    2025: 3 of 4 · 2026: 4 of 4
   careful gradient boosting                               53.0%  (52.7 – 53.2)    50.4%  (50.1 – 50.8)    52.8%  (52.5 – 53.0)    51.0%  (50.8 – 51.2)    2025: 1 of 4 · 2026: 1 of 4
   forest + careful boosting blend                         53.4%  (53.3 – 53.5)    50.9%  (50.6 – 51.3)    52.8%  (52.6 – 53.0)    51.5%  (51.4 – 51.5)    2025: 2 of 4 · 2026: 2 of 4
   careful extra trees                                     53.9%  (53.7 – 54.1)    52.0%  (51.6 – 52.2)    53.2%  (53.1 – 53.3)    51.8%  (51.4 – 52.2)    2025: 4 of 4 · 2026: 4 of 4
   second opinion (two models)                             52.8%  (52.5 – 53.4)    51.1%  (50.8 – 51.7)    52.7%  (52.4 – 52.9)    51.6%  (51.1 – 52.3)    2025: 2 of 4 · 2026: 3 of 4
   calibrated gradient boosting                            53.5%  (53.0 – 54.1)    50.8%  (50.2 – 51.8)    52.5%  (52.0 – 52.8)    51.3%  (51.2 – 51.5)    2025: 4 of 4 · 2026: 2 of 4
   similar past moments (nearest neighbours)               50.6%  (50.4 – 51.3)    51.3%  (50.6 – 52.2)    51.4%  (51.2 – 51.9)    51.0%  (50.5 – 51.4)    2025: 0 of 4 · 2026: 3 of 4
   additive boosting (no interactions)                     51.5%  (50.5 – 52.1)    50.0%  (49.1 – 50.5)    52.0%  (51.8 – 52.3)    50.9%  (50.7 – 51.2)    2025: 0 of 4 · 2026: 1 of 4
   curved border (kernel machine)                          52.4%  (51.7 – 53.8)    51.3%  (50.4 – 52.0)    52.5%  (52.2 – 52.7)    51.1%  (50.3 – 51.3)    2025: 1 of 4 · 2026: 3 of 4
   smooth additive curves (GAM)                            52.7%  (52.4 – 53.2)    49.5%  (49.3 – 49.7)    52.5%  (52.2 – 52.6)    50.6%  (50.3 – 50.7)    2025: 1 of 4 · 2026: 0 of 4
   extra trees + boosting blend                            53.8%  (53.2 – 54.2)    51.4%  (50.9 – 51.8)    53.2%  (53.0 – 53.4)    51.7%  (51.4 – 52.0)    2025: 4 of 4 · 2026: 3 of 4
   stacking (three models, learned weights)                54.1%  (53.8 – 54.3)    51.3%  (51.1 – 51.6)    53.1%  (53.0 – 53.3)    51.6%  (51.4 – 51.9)    2025: 4 of 4 · 2026: 2 of 4
   three-way blend (extra trees, boosting, additive)       53.7%  (53.2 – 54.0)    51.4%  (51.1 – 51.7)    53.2%  (53.0 – 53.3)    51.5%  (51.4 – 51.6)    2025: 4 of 4 · 2026: 4 of 4
   boosting on random halves of the inputs                 53.4%  (52.9 – 53.8)    51.1%  (50.8 – 51.5)    52.9%  (52.7 – 53.1)    51.4%  (51.1 – 51.7)    2025: 2 of 4 · 2026: 2 of 4
   shrinkage discriminant (LDA)                            52.4%  (52.1 – 52.7)    50.4%  (50.0 – 50.6)    53.0%  (52.8 – 53.2)    50.8%  (50.8 – 50.9)    2025: 1 of 4 · 2026: 1 of 4
   totally random trees                                    53.1%  (52.7 – 53.5)    51.1%  (50.7 – 51.5)    52.8%  (52.7 – 53.0)    51.5%  (51.4 – 51.6)    2025: 2 of 4 · 2026: 2 of 4
   extra trees + additive blend                            53.6%  (53.5 – 53.9)    51.4%  (50.8 – 51.8)    53.1%  (52.9 – 53.3)    51.6%  (51.4 – 51.9)    2025: 3 of 4 · 2026: 4 of 4
   naive Bayes (every input votes alone)                   51.4%  (50.8 – 51.8)    48.7%  (48.2 – 49.0)    50.5%  (50.2 – 50.9)    49.8%  (49.7 – 49.9)    2025: 0 of 4 · 2026: 0 of 4
   three families blend (trees, additive, straight line)   53.5%  (53.2 – 53.8)    51.0%  (50.6 – 51.4)    53.1%  (52.9 – 53.3)    51.4%  (51.2 – 51.7)    2025: 3 of 4 · 2026: 3 of 4

   average (lowest – highest). A change is only real if it is better in most runs on BOTH years.
🧠 MODEL CHOICE · GOLD

🧠 D · A MODEL PER CANDLE SIZE · GOLD · GOLD · 1h candles only · every model learns and is scored on 1h alone · 4 runs
                                                           most-sure 10% · 2025    most-sure 10% · 2026    most-sure 25% · 2025    most-sure 25% · 2026    better than now at 10% (runs)
   gradient boosting (now)                                 51.9%  (50.4 – 53.0)    55.0%  (53.7 – 56.4)    52.6%  (51.7 – 53.5)    50.3%  (49.0 – 51.4)    —
   random forest                                           56.5%  (54.6 – 58.4)    53.6%  (52.6 – 54.8)    54.2%  (53.6 – 54.6)    50.4%  (49.9 – 50.9)    2025: 4 of 4 · 2026: 1 of 4
   extra trees                                             57.5%  (55.8 – 58.5)    54.5%  (53.5 – 55.4)    54.6%  (54.0 – 55.1)    51.8%  (51.3 – 52.5)    2025: 4 of 4 · 2026: 1 of 4
   careful gradient boosting                               55.1%  (51.5 – 57.1)    51.6%  (49.4 – 54.6)    54.0%  (53.1 – 54.6)    50.0%  (49.0 – 50.9)    2025: 3 of 4 · 2026: 0 of 4
   forest + careful boosting blend                         56.5%  (53.5 – 58.0)    53.7%  (51.5 – 57.3)    54.2%  (54.0 – 54.4)    50.3%  (49.8 – 51.1)    2025: 4 of 4 · 2026: 1 of 4
   careful extra trees                                     56.9%  (55.3 – 59.4)    54.2%  (53.1 – 55.9)    53.9%  (53.4 – 54.6)    51.2%  (50.7 – 51.8)    2025: 4 of 4 · 2026: 1 of 4
   second opinion (two models)                             50.4%  (48.8 – 52.1)    52.8%  (50.7 – 55.1)    51.6%  (50.6 – 52.7)    50.2%  (49.2 – 51.7)    2025: 0 of 4 · 2026: 0 of 4
   calibrated gradient boosting                            52.4%  (51.0 – 54.1)    54.7%  (53.0 – 56.0)    52.7%  (51.7 – 53.8)    51.0%  (49.2 – 52.1)    2025: 3 of 4 · 2026: 1 of 4
   similar past moments (nearest neighbours)               53.4%  (50.8 – 55.5)    51.7%  (51.0 – 53.3)    52.8%  (52.3 – 53.3)    50.3%  (49.4 – 52.2)    2025: 3 of 4 · 2026: 0 of 4
   additive boosting (no interactions)                     55.5%  (52.6 – 58.4)    54.0%  (51.3 – 56.2)    54.1%  (53.4 – 55.4)    51.0%  (50.2 – 52.6)    2025: 3 of 4 · 2026: 1 of 4
   curved border (kernel machine)                          55.0%  (53.8 – 56.6)    51.9%  (51.2 – 52.7)    53.2%  (52.4 – 54.0)    51.6%  (50.0 – 52.3)    2025: 4 of 4 · 2026: 0 of 4
   smooth additive curves (GAM)                            51.2%  (48.6 – 54.5)    51.6%  (51.0 – 52.5)    51.9%  (50.9 – 52.5)    50.6%  (50.0 – 51.7)    2025: 2 of 4 · 2026: 0 of 4
   extra trees + boosting blend                            54.1%  (52.7 – 55.8)    55.7%  (54.0 – 58.2)    53.4%  (52.3 – 54.7)    51.3%  (50.0 – 52.6)    2025: 3 of 4 · 2026: 3 of 4
   three-way blend (extra trees, boosting, additive)       54.7%  (52.6 – 57.6)    56.7%  (55.0 – 59.3)    54.1%  (53.3 – 54.7)    51.5%  (49.7 – 53.1)    2025: 3 of 4 · 2026: 3 of 4
   boosting on random halves of the inputs                 53.9%  (51.5 – 56.9)    53.8%  (52.8 – 54.9)    53.3%  (52.1 – 55.6)    50.9%  (50.1 – 51.4)    2025: 3 of 4 · 2026: 1 of 4
   shrinkage discriminant (LDA)                            55.4%  (54.4 – 56.8)    53.2%  (51.5 – 54.8)    54.7%  (54.3 – 55.1)    51.6%  (51.1 – 52.4)    2025: 4 of 4 · 2026: 0 of 4
   totally random trees                                    57.6%  (55.4 – 59.7)    52.5%  (51.5 – 54.0)    54.2%  (53.7 – 54.8)    50.7%  (50.1 – 51.2)    2025: 4 of 4 · 2026: 0 of 4
   extra trees + additive blend                            57.4%  (55.0 – 59.6)    55.9%  (55.1 – 56.7)    54.5%  (53.8 – 55.2)    50.9%  (50.4 – 51.8)    2025: 4 of 4 · 2026: 2 of 4
   naive Bayes (every input votes alone)                   52.3%  (51.8 – 53.1)    49.9%  (48.8 – 50.9)    53.0%  (52.2 – 53.6)    50.7%  (50.4 – 51.0)    2025: 3 of 4 · 2026: 0 of 4
   three families blend (trees, additive, straight line)   58.7%  (57.1 – 60.0)    54.2%  (52.9 – 55.0)    54.7%  (54.2 – 54.9)    51.1%  (50.8 – 51.4)    2025: 4 of 4 · 2026: 1 of 4

🧠 D · A MODEL PER CANDLE SIZE · GOLD · GOLD · 3h candles only · every model learns and is scored on 3h alone · 4 runs
                                                           most-sure 10% · 2025    most-sure 10% · 2026    most-sure 25% · 2025    most-sure 25% · 2026    better than now at 10% (runs)
   gradient boosting (now)                                 51.3%  (49.8 – 54.5)    43.0%  (40.1 – 47.2)    51.3%  (50.9 – 51.8)    49.4%  (47.6 – 51.5)    —
   random forest                                           52.2%  (50.4 – 54.3)    46.0%  (40.1 – 51.0)    49.0%  (46.5 – 51.3)    48.0%  (46.2 – 49.4)    2025: 3 of 4 · 2026: 3 of 4
   extra trees                                             43.9%  (42.9 – 45.2)    46.4%  (42.1 – 50.6)    46.8%  (46.3 – 47.4)    46.7%  (45.9 – 47.2)    2025: 0 of 4 · 2026: 2 of 4
   careful gradient boosting                               50.8%  (47.2 – 53.2)    46.9%  (42.5 – 50.8)    51.8%  (49.2 – 54.3)    49.3%  (46.9 – 52.4)    2025: 1 of 4 · 2026: 4 of 4
   forest + careful boosting blend                         50.2%  (45.4 – 52.8)    46.7%  (44.1 – 50.6)    49.8%  (47.3 – 51.6)    48.6%  (46.4 – 51.7)    2025: 2 of 4 · 2026: 4 of 4
   careful extra trees                                     43.9%  (42.9 – 45.7)    47.6%  (44.3 – 51.2)    47.1%  (46.3 – 47.6)    46.5%  (45.8 – 48.1)    2025: 0 of 4 · 2026: 4 of 4
   second opinion (two models)                             52.5%  (50.7 – 55.8)    43.8%  (39.6 – 47.0)    51.5%  (50.7 – 52.6)    48.0%  (46.8 – 49.1)    2025: 3 of 4 · 2026: 1 of 4
   calibrated gradient boosting                            51.4%  (48.9 – 52.6)    44.9%  (42.5 – 47.2)    51.2%  (50.6 – 52.0)    48.6%  (48.0 – 49.6)    2025: 2 of 4 · 2026: 3 of 4
   similar past moments (nearest neighbours)               47.8%  (45.7 – 49.4)    46.8%  (45.7 – 48.1)    47.2%  (46.1 – 48.1)    47.8%  (46.9 – 49.6)    2025: 0 of 4 · 2026: 4 of 4
   additive boosting (no interactions)                     49.9%  (46.8 – 54.6)    48.1%  (45.4 – 53.0)    50.8%  (50.0 – 51.8)    50.4%  (49.6 – 52.0)    2025: 1 of 4 · 2026: 4 of 4
   curved border (kernel machine)                          47.5%  (47.0 – 48.1)    41.1%  (40.1 – 42.3)    46.9%  (45.3 – 48.2)    43.9%  (42.8 – 45.6)    2025: 0 of 4 · 2026: 1 of 4
   smooth additive curves (GAM)                            46.4%  (44.1 – 48.0)    51.8%  (48.1 – 55.9)    47.3%  (46.5 – 48.0)    50.6%  (48.4 – 52.0)    2025: 0 of 4 · 2026: 4 of 4
   extra trees + boosting blend                            50.1%  (49.1 – 53.0)    43.2%  (40.8 – 46.3)    50.3%  (49.4 – 51.0)    48.5%  (46.4 – 49.6)    2025: 0 of 4 · 2026: 1 of 4
   three-way blend (extra trees, boosting, additive)       49.3%  (47.2 – 52.0)    43.5%  (40.1 – 46.8)    51.4%  (50.1 – 52.4)    48.4%  (47.2 – 49.6)    2025: 0 of 4 · 2026: 2 of 4
   boosting on random halves of the inputs                 46.5%  (44.2 – 50.9)    50.3%  (46.8 – 53.5)    48.1%  (47.0 – 49.4)    49.9%  (49.2 – 50.5)    2025: 1 of 4 · 2026: 4 of 4
   shrinkage discriminant (LDA)                            48.5%  (47.6 – 50.0)    57.7%  (55.2 – 59.2)    46.5%  (45.8 – 47.0)    52.6%  (50.0 – 54.3)    2025: 0 of 4 · 2026: 4 of 4
   totally random trees                                    43.3%  (40.7 – 45.2)    53.3%  (49.9 – 55.9)    45.2%  (44.9 – 45.4)    49.6%  (49.0 – 50.6)    2025: 0 of 4 · 2026: 4 of 4
   extra trees + additive blend                            47.1%  (45.9 – 48.3)    44.5%  (38.8 – 49.4)    48.6%  (47.8 – 49.8)    48.1%  (46.3 – 49.6)    2025: 0 of 4 · 2026: 2 of 4
   naive Bayes (every input votes alone)                   44.9%  (44.1 – 45.9)    52.6%  (50.6 – 54.1)    50.3%  (50.2 – 50.6)    50.9%  (50.4 – 51.4)    2025: 0 of 4 · 2026: 4 of 4
   three families blend (trees, additive, straight line)   48.8%  (47.0 – 50.2)    50.8%  (47.7 – 54.1)    48.4%  (47.8 – 48.8)    49.6%  (48.1 – 50.8)    2025: 1 of 4 · 2026: 4 of 4

   average (lowest – highest). A change is only real if it is better in most runs on BOTH years.

🧠 MODEL CHOICE · FOREX

🧠 D · A MODEL PER CANDLE SIZE · FOREX · EURUSD, GBPUSD, USDJPY · 1h candles only · every model learns and is scored on 1h alone · 4 runs
                                                           most-sure 10% · 2025    most-sure 10% · 2026    most-sure 25% · 2025    most-sure 25% · 2026    better than now at 10% (runs)
   gradient boosting (now)                                 51.0%  (50.4 – 51.4)    50.4%  (50.0 – 51.1)    51.2%  (49.9 – 52.5)    50.0%  (49.8 – 50.2)    —
   random forest                                           50.7%  (50.0 – 51.5)    50.4%  (50.0 – 51.2)    50.4%  (50.2 – 50.7)    50.6%  (50.1 – 51.1)    2025: 1 of 4 · 2026: 3 of 4
   extra trees                                             50.9%  (49.1 – 52.4)    51.3%  (50.9 – 52.2)    50.5%  (49.8 – 50.8)    50.9%  (50.4 – 51.6)    2025: 3 of 4 · 2026: 3 of 4
   careful gradient boosting                               50.9%  (49.9 – 52.1)    50.0%  (49.5 – 50.6)    50.7%  (50.3 – 51.4)    50.0%  (49.7 – 50.3)    2025: 2 of 4 · 2026: 2 of 4
   forest + careful boosting blend                         51.1%  (50.9 – 51.4)    51.0%  (50.3 – 51.9)    50.6%  (50.1 – 50.9)    50.3%  (50.1 – 50.6)    2025: 2 of 4 · 2026: 4 of 4
   careful extra trees                                     51.1%  (50.5 – 52.0)    51.0%  (50.3 – 51.7)    50.6%  (50.3 – 51.1)    50.6%  (50.0 – 50.9)    2025: 2 of 4 · 2026: 3 of 4
   second opinion (two models)                             51.1%  (50.3 – 51.9)    50.7%  (49.7 – 51.5)    50.9%  (50.1 – 51.5)    50.0%  (49.1 – 51.0)    2025: 2 of 4 · 2026: 2 of 4
   calibrated gradient boosting                            51.9%  (50.9 – 52.7)    49.9%  (47.8 – 52.0)    51.0%  (50.0 – 52.1)    49.7%  (48.5 – 50.7)    2025: 3 of 4 · 2026: 2 of 4
   similar past moments (nearest neighbours)               51.1%  (50.8 – 51.3)    50.0%  (49.2 – 50.9)    50.6%  (50.3 – 51.3)    50.0%  (49.2 – 50.8)    2025: 2 of 4 · 2026: 1 of 4
   additive boosting (no interactions)                     49.8%  (48.6 – 51.6)    49.5%  (48.5 – 50.5)    50.1%  (49.4 – 50.5)    49.6%  (48.9 – 50.6)    2025: 1 of 4 · 2026: 1 of 4
   curved border (kernel machine)                          50.2%  (49.8 – 50.8)    51.3%  (50.5 – 52.1)    49.6%  (49.0 – 49.9)    51.2%  (50.1 – 51.7)    2025: 1 of 4 · 2026: 4 of 4
   smooth additive curves (GAM)                            50.5%  (50.0 – 51.0)    50.3%  (48.8 – 51.0)    49.8%  (49.3 – 50.1)    50.2%  (49.7 – 50.7)    2025: 0 of 4 · 2026: 3 of 4
   extra trees + boosting blend                            51.8%  (50.9 – 52.4)    50.7%  (50.0 – 51.3)    51.0%  (50.4 – 51.4)    50.4%  (50.0 – 50.8)    2025: 3 of 4 · 2026: 4 of 4
   three-way blend (extra trees, boosting, additive)       51.9%  (50.9 – 52.7)    50.8%  (50.1 – 51.7)    51.0%  (50.6 – 51.3)    50.1%  (49.6 – 50.6)    2025: 4 of 4 · 2026: 4 of 4
   boosting on random halves of the inputs                 51.7%  (50.5 – 53.2)    50.8%  (49.8 – 51.2)    51.0%  (50.3 – 51.5)    50.2%  (49.6 – 50.6)    2025: 3 of 4 · 2026: 3 of 4
   shrinkage discriminant (LDA)                            49.6%  (48.7 – 51.0)    51.7%  (51.4 – 52.3)    50.2%  (49.6 – 50.8)    51.1%  (50.6 – 51.8)    2025: 1 of 4 · 2026: 4 of 4
   totally random trees                                    50.3%  (49.9 – 50.9)    51.0%  (49.6 – 53.3)    50.3%  (50.0 – 50.6)    51.0%  (50.4 – 51.7)    2025: 0 of 4 · 2026: 2 of 4
   extra trees + additive blend                            50.9%  (50.1 – 51.7)    50.8%  (50.2 – 51.2)    50.5%  (50.2 – 50.8)    50.3%  (50.0 – 51.0)    2025: 1 of 4 · 2026: 3 of 4
   naive Bayes (every input votes alone)                   49.5%  (48.3 – 50.7)    50.9%  (49.7 – 51.6)    49.6%  (49.4 – 49.8)    50.4%  (49.6 – 50.8)    2025: 0 of 4 · 2026: 3 of 4
   three families blend (trees, additive, straight line)   51.1%  (50.5 – 51.7)    51.2%  (50.6 – 51.8)    50.5%  (50.1 – 50.7)    50.8%  (50.2 – 51.5)    2025: 3 of 4 · 2026: 3 of 4

🧠 D · A MODEL PER CANDLE SIZE · FOREX · EURUSD, GBPUSD, USDJPY · 3h candles only · every model learns and is scored on 3h alone · 4 runs
                                                           most-sure 10% · 2025    most-sure 10% · 2026    most-sure 25% · 2025    most-sure 25% · 2026    better than now at 10% (runs)
   gradient boosting (now)                                 49.3%  (47.4 – 50.9)    47.9%  (46.4 – 50.0)    48.9%  (46.9 – 51.1)    48.5%  (46.9 – 49.9)    —
   random forest                                           48.9%  (48.2 – 49.6)    50.9%  (49.7 – 52.4)    48.6%  (48.2 – 48.9)    51.2%  (50.1 – 52.7)    2025: 1 of 4 · 2026: 3 of 4
   extra trees                                             49.2%  (48.2 – 50.2)    55.1%  (55.0 – 55.4)    49.6%  (49.1 – 50.1)    52.9%  (52.5 – 53.5)    2025: 1 of 4 · 2026: 4 of 4
   careful gradient boosting                               49.8%  (49.0 – 50.8)    51.6%  (49.7 – 53.1)    48.0%  (47.1 – 48.8)    51.0%  (50.0 – 52.1)    2025: 2 of 4 · 2026: 4 of 4
   forest + careful boosting blend                         49.5%  (47.5 – 51.8)    50.7%  (48.8 – 51.7)    48.2%  (47.5 – 48.8)    51.4%  (50.1 – 52.4)    2025: 3 of 4 · 2026: 4 of 4
   careful extra trees                                     47.9%  (47.1 – 49.8)    55.1%  (54.6 – 56.0)    48.9%  (48.4 – 50.1)    53.7%  (52.2 – 55.4)    2025: 1 of 4 · 2026: 4 of 4
   second opinion (two models)                             49.2%  (48.7 – 49.4)    49.8%  (48.0 – 51.2)    49.4%  (48.9 – 50.5)    49.7%  (48.1 – 51.2)    2025: 1 of 4 · 2026: 4 of 4
   calibrated gradient boosting                            48.4%  (44.8 – 51.9)    50.3%  (48.9 – 51.7)    48.5%  (47.0 – 49.7)    49.6%  (49.0 – 50.9)    2025: 1 of 4 · 2026: 3 of 4
   similar past moments (nearest neighbours)               49.9%  (48.1 – 52.2)    51.5%  (48.3 – 54.2)    49.6%  (48.6 – 50.6)    52.0%  (50.3 – 53.3)    2025: 2 of 4 · 2026: 4 of 4
   additive boosting (no interactions)                     49.9%  (48.2 – 51.2)    52.5%  (51.5 – 53.5)    49.1%  (48.8 – 49.5)    52.6%  (51.6 – 53.3)    2025: 3 of 4 · 2026: 4 of 4
   curved border (kernel machine)                          50.8%  (49.8 – 52.0)    54.8%  (53.8 – 55.6)    50.9%  (50.3 – 51.4)    52.5%  (51.3 – 53.1)    2025: 3 of 4 · 2026: 4 of 4
   smooth additive curves (GAM)                            50.7%  (49.7 – 51.3)    54.2%  (52.8 – 55.1)    49.3%  (48.8 – 49.8)    54.2%  (53.4 – 54.9)    2025: 4 of 4 · 2026: 4 of 4
   extra trees + boosting blend                            50.5%  (48.4 – 52.1)    50.7%  (50.2 – 51.5)    48.9%  (47.1 – 50.6)    49.8%  (49.1 – 50.6)    2025: 4 of 4 · 2026: 4 of 4
   three-way blend (extra trees, boosting, additive)       50.2%  (46.9 – 52.1)    51.6%  (50.8 – 52.1)    48.8%  (47.6 – 49.4)    51.1%  (50.3 – 53.1)    2025: 3 of 4 · 2026: 4 of 4
   boosting on random halves of the inputs                 50.8%  (50.1 – 51.4)    52.3%  (50.0 – 53.4)    50.7%  (49.6 – 51.7)    49.8%  (47.6 – 51.5)    2025: 4 of 4 · 2026: 4 of 4
   shrinkage discriminant (LDA)                            51.2%  (50.1 – 52.8)    56.7%  (55.7 – 58.4)    50.6%  (49.9 – 51.7)    54.1%  (53.3 – 55.0)    2025: 4 of 4 · 2026: 4 of 4
   totally random trees                                    49.6%  (49.0 – 50.8)    52.9%  (50.6 – 55.2)    49.1%  (48.2 – 50.0)    51.9%  (51.0 – 53.1)    2025: 1 of 4 · 2026: 4 of 4
   extra trees + additive blend                            48.5%  (46.8 – 50.4)    54.7%  (53.4 – 56.0)    48.8%  (48.6 – 49.3)    52.9%  (51.4 – 53.8)    2025: 2 of 4 · 2026: 4 of 4
   naive Bayes (every input votes alone)                   53.8%  (52.2 – 55.5)    55.3%  (54.1 – 56.6)    52.3%  (51.9 – 53.0)    52.5%  (51.8 – 53.0)    2025: 4 of 4 · 2026: 4 of 4
   three families blend (trees, additive, straight line)   49.7%  (49.1 – 50.3)    55.8%  (54.0 – 58.2)    49.1%  (48.7 – 49.5)    53.6%  (52.1 – 54.9)    2025: 2 of 4 · 2026: 4 of 4

   average (lowest – highest). A change is only real if it is better in most runs on BOTH years.

🧠 MODEL CHOICE · CRYPTO

🧠 D · A MODEL PER CANDLE SIZE · CRYPTO · BTC, ETH, SOL, XRP · 1h candles only · every model learns and is scored on 1h alone · 4 runs
                                                           most-sure 10% · 2025    most-sure 10% · 2026    most-sure 25% · 2025    most-sure 25% · 2026    better than now at 10% (runs)
   gradient boosting (now)                                 51.8%  (50.8 – 52.7)    51.0%  (50.0 – 51.8)    52.4%  (52.1 – 52.9)    51.3%  (50.8 – 51.6)    —
   random forest                                           52.4%  (51.9 – 52.9)    51.3%  (51.0 – 51.6)    52.3%  (52.2 – 52.5)    51.3%  (51.0 – 51.9)    2025: 3 of 4 · 2026: 1 of 4
   extra trees                                             53.5%  (53.3 – 53.6)    51.6%  (51.2 – 52.3)    53.1%  (53.0 – 53.2)    51.7%  (51.4 – 52.1)    2025: 4 of 4 · 2026: 4 of 4
   careful gradient boosting                               52.0%  (51.5 – 52.5)    50.3%  (49.9 – 51.1)    52.5%  (52.2 – 52.8)    51.2%  (50.9 – 51.7)    2025: 2 of 4 · 2026: 0 of 4
   forest + careful boosting blend                         52.5%  (51.9 – 53.0)    50.6%  (50.4 – 50.8)    52.4%  (52.2 – 52.6)    51.2%  (50.7 – 51.7)    2025: 3 of 4 · 2026: 1 of 4
   careful extra trees                                     53.7%  (53.4 – 54.1)    52.0%  (51.3 – 52.5)    53.1%  (52.8 – 53.2)    51.6%  (51.3 – 52.0)    2025: 4 of 4 · 2026: 4 of 4
   second opinion (two models)                             51.8%  (51.1 – 52.6)    50.6%  (50.0 – 51.4)    52.2%  (51.8 – 52.5)    51.1%  (50.5 – 51.5)    2025: 1 of 4 · 2026: 1 of 4
   calibrated gradient boosting                            52.3%  (51.5 – 53.0)    50.9%  (50.3 – 51.5)    52.5%  (51.8 – 53.1)    51.3%  (51.0 – 52.1)    2025: 3 of 4 · 2026: 2 of 4
   similar past moments (nearest neighbours)               50.7%  (50.3 – 51.2)    52.3%  (51.6 – 52.7)    51.9%  (51.6 – 52.0)    51.6%  (51.3 – 52.3)    2025: 1 of 4 · 2026: 4 of 4
   additive boosting (no interactions)                     51.4%  (50.5 – 51.9)    49.9%  (49.3 – 50.3)    51.6%  (51.4 – 52.1)    50.8%  (50.2 – 51.1)    2025: 1 of 4 · 2026: 0 of 4
   curved border (kernel machine)                          52.8%  (52.6 – 53.2)    50.6%  (49.8 – 51.8)    52.9%  (52.8 – 53.0)    50.8%  (50.0 – 51.7)    2025: 4 of 4 · 2026: 2 of 4
   smooth additive curves (GAM)                            52.0%  (51.9 – 52.1)    49.8%  (49.1 – 50.2)    52.3%  (52.2 – 52.4)    50.6%  (50.0 – 51.0)    2025: 2 of 4 · 2026: 0 of 4
   extra trees + boosting blend                            53.2%  (52.4 – 53.9)    51.3%  (50.4 – 52.0)    53.0%  (52.5 – 53.4)    51.6%  (51.1 – 52.0)    2025: 4 of 4 · 2026: 4 of 4
   three-way blend (extra trees, boosting, additive)       53.1%  (52.2 – 54.0)    50.7%  (50.3 – 51.3)    52.8%  (52.4 – 53.3)    51.5%  (51.1 – 51.8)    2025: 4 of 4 · 2026: 1 of 4
   boosting on random halves of the inputs                 53.3%  (52.8 – 53.6)    51.2%  (50.8 – 51.9)    52.6%  (52.2 – 53.3)    51.6%  (51.1 – 52.3)    2025: 4 of 4 · 2026: 3 of 4
   shrinkage discriminant (LDA)                            52.2%  (52.1 – 52.4)    50.0%  (49.7 – 50.5)    53.2%  (52.9 – 53.4)    50.7%  (50.3 – 51.2)    2025: 2 of 4 · 2026: 1 of 4
   totally random trees                                    53.3%  (53.1 – 53.5)    51.1%  (50.6 – 51.5)    53.0%  (52.8 – 53.0)    51.6%  (51.4 – 51.9)    2025: 4 of 4 · 2026: 2 of 4
   extra trees + additive blend                            53.1%  (52.7 – 53.6)    51.1%  (50.6 – 51.5)    52.8%  (52.5 – 53.0)    51.3%  (51.0 – 51.7)    2025: 4 of 4 · 2026: 3 of 4
   naive Bayes (every input votes alone)                   52.0%  (51.5 – 52.4)    48.9%  (48.7 – 49.1)    51.7%  (51.4 – 51.9)    49.6%  (49.2 – 49.9)    2025: 2 of 4 · 2026: 0 of 4
   three families blend (trees, additive, straight line)   53.4%  (53.0 – 53.8)    50.6%  (50.0 – 50.8)    53.0%  (52.8 – 53.2)    51.2%  (51.0 – 51.6)    2025: 4 of 4 · 2026: 1 of 4

🧠 D · A MODEL PER CANDLE SIZE · CRYPTO · BTC, ETH, SOL, XRP · 3h candles only · every model learns and is scored on 3h alone · 4 runs
                                                           most-sure 10% · 2025    most-sure 10% · 2026    most-sure 25% · 2025    most-sure 25% · 2026    better than now at 10% (runs)
   gradient boosting (now)                                 53.3%  (52.5 – 54.5)    54.5%  (53.4 – 55.5)    51.8%  (51.4 – 52.2)    52.9%  (52.5 – 53.2)    —
   random forest                                           53.2%  (52.0 – 54.1)    55.1%  (54.2 – 55.9)    52.6%  (51.8 – 53.5)    53.6%  (52.6 – 54.5)    2025: 1 of 4 · 2026: 3 of 4
   extra trees                                             53.9%  (52.7 – 54.6)    54.4%  (53.7 – 55.7)    53.5%  (53.1 – 53.8)    53.7%  (53.6 – 54.1)    2025: 3 of 4 · 2026: 2 of 4
   careful gradient boosting                               52.8%  (51.5 – 54.4)    54.0%  (53.6 – 54.2)    52.5%  (52.0 – 52.9)    52.5%  (52.0 – 53.0)    2025: 1 of 4 · 2026: 2 of 4
   forest + careful boosting blend                         52.7%  (51.4 – 53.7)    55.0%  (54.5 – 55.4)    52.6%  (52.0 – 53.3)    53.1%  (52.3 – 53.9)    2025: 1 of 4 · 2026: 3 of 4
   careful extra trees                                     53.5%  (52.8 – 54.2)    53.2%  (52.4 – 54.3)    53.6%  (52.9 – 54.5)    53.4%  (53.2 – 53.7)    2025: 3 of 4 · 2026: 1 of 4
   second opinion (two models)                             54.2%  (53.6 – 54.6)    54.6%  (54.0 – 55.2)    52.4%  (51.5 – 52.9)    53.5%  (53.0 – 54.6)    2025: 4 of 4 · 2026: 1 of 4
   calibrated gradient boosting                            53.4%  (52.0 – 54.3)    53.7%  (52.6 – 55.1)    52.9%  (52.1 – 53.9)    52.8%  (52.6 – 53.2)    2025: 1 of 4 · 2026: 1 of 4
   similar past moments (nearest neighbours)               51.9%  (51.0 – 52.8)    51.9%  (47.9 – 53.8)    51.9%  (51.4 – 52.4)    51.9%  (50.5 – 53.0)    2025: 1 of 4 · 2026: 0 of 4
   additive boosting (no interactions)                     53.0%  (52.3 – 54.1)    54.6%  (54.2 – 55.0)    52.6%  (51.6 – 53.7)    53.3%  (52.4 – 53.6)    2025: 2 of 4 · 2026: 2 of 4
   curved border (kernel machine)                          52.2%  (50.8 – 52.9)    53.9%  (53.2 – 54.1)    52.8%  (51.8 – 53.3)    52.5%  (51.7 – 53.0)    2025: 0 of 4 · 2026: 0 of 4
   smooth additive curves (GAM)                            53.9%  (53.5 – 54.5)    52.8%  (51.6 – 53.8)    53.9%  (53.4 – 54.3)    52.3%  (51.6 – 52.6)    2025: 3 of 4 · 2026: 0 of 4
   extra trees + boosting blend                            53.4%  (52.8 – 54.4)    55.4%  (54.6 – 56.2)    52.9%  (52.5 – 53.3)    53.6%  (53.3 – 54.0)    2025: 2 of 4 · 2026: 4 of 4
   three-way blend (extra trees, boosting, additive)       53.7%  (53.4 – 54.1)    56.0%  (55.8 – 56.3)    53.1%  (52.5 – 54.1)    53.6%  (53.0 – 54.0)    2025: 2 of 4 · 2026: 4 of 4
   boosting on random halves of the inputs                 51.5%  (50.4 – 52.7)    54.4%  (53.6 – 55.6)    52.0%  (51.2 – 53.4)    53.5%  (53.2 – 54.3)    2025: 0 of 4 · 2026: 2 of 4
   shrinkage discriminant (LDA)                            52.6%  (52.0 – 53.6)    54.4%  (53.0 – 56.0)    52.8%  (52.4 – 53.1)    52.8%  (52.2 – 53.5)    2025: 1 of 4 · 2026: 2 of 4
   totally random trees                                    51.9%  (51.4 – 52.8)    55.6%  (54.0 – 56.7)    53.0%  (52.3 – 53.5)    54.4%  (54.1 – 54.7)    2025: 0 of 4 · 2026: 3 of 4
   extra trees + additive blend                            53.3%  (52.2 – 54.3)    54.1%  (53.0 – 55.3)    53.1%  (52.6 – 53.5)    53.8%  (53.4 – 54.2)    2025: 1 of 4 · 2026: 1 of 4
   naive Bayes (every input votes alone)                   51.1%  (49.2 – 52.9)    50.6%  (49.2 – 51.3)    51.4%  (51.0 – 51.8)    53.8%  (53.6 – 54.1)    2025: 0 of 4 · 2026: 0 of 4
   three families blend (trees, additive, straight line)   52.9%  (51.4 – 53.6)    55.2%  (53.8 – 56.2)    53.5%  (52.7 – 54.0)    53.9%  (53.7 – 54.0)    2025: 1 of 4 · 2026: 3 of 4

   average (lowest – highest). A change is only real if it is better in most runs on BOTH years.
```

## Inputs (patterns, candle patterns, news, other ideas)

```
🏆 SCOREBOARD · CRYPTO · 1h, 3h · the model now: 52.8% on 2025, 50.5% on 2026
   idea                        result                  2025 (points, runs better)    2026 (points, runs better)    
   fed_decision                ✅ HELPS                 +2.10   6 of 6                +1.84   6 of 6                
   bollinger                   ✅ HELPS                 +0.52   5 of 6                +2.59   6 of 6                
   yesterday_levels            ✅ HELPS                 +0.39   5 of 6                +2.43   6 of 6                
   trend_or_chop               ✅ HELPS                 +1.04   6 of 6                +1.77   6 of 6                
   session_moves               ✅ HELPS                 +1.46   6 of 6                +1.32   5 of 6                
   renko_bricks                ✅ HELPS                 +0.59   5 of 6                +2.09   6 of 6                
   vwap_distance               ➖ no real difference    +0.42   3 of 6                +2.25   6 of 6                
   candles_exhaustion          ➖ no real difference    +0.08   4 of 6                +2.51   6 of 6                
   macd                        ➖ no real difference    -0.40   2 of 6                +2.82   6 of 6                
   pivot_points                ✅ HELPS                 +0.28   5 of 6                +2.04   6 of 6                
   breakout_20                 ✅ HELPS                 +0.55   5 of 6                +1.70   5 of 6                
   dollar_strength             ➖ no real difference    +0.17   4 of 6                +2.03   6 of 6                
   regression_channel          ➖ no real difference    +0.43   4 of 6                +1.51   6 of 6                
   trend_averages              ➖ no real difference    +0.10   4 of 6                +1.80   5 of 6                
   candle_streak               ✅ HELPS                 +0.27   5 of 6                +1.60   6 of 6                
   volatility_contraction      ✅ HELPS                 +1.06   6 of 6                +0.80   5 of 6                
   multi_day_momentum          ➖ no real difference    +0.80   5 of 6                +0.99   4 of 6                
   market_structure            ➖ no real difference    +0.33   4 of 6                +1.42   6 of 6                
   trailing_stops              ➖ no real difference    +0.34   4 of 6                +1.25   5 of 6                
   abcd_harmonic               ➖ no real difference    +0.01   3 of 6                +1.55   5 of 6                
   volume_profile              ➖ no real difference    +0.35   3 of 6                +1.19   5 of 6                
   candles_bigger              ➖ no real difference    -0.18   3 of 6                +1.70   5 of 6                
   fair_value_gap              ✅ HELPS                 +0.48   5 of 6                +1.03   5 of 6                
   crypto_winners_5            ➖ no real difference    +0.42   8 of 12               +1.08   10 of 12              
   heikin_ashi                 ✅ HELPS                 +0.45   5 of 6                +1.00   5 of 6                
   three_drives                ➖ no real difference    +0.94   6 of 6                +0.49   4 of 6                
   rsi                         ➖ no real difference    +0.47   4 of 6                +0.96   5 of 6                
   wick_pressure               ✅ HELPS                 +0.55   5 of 6                +0.66   5 of 6                
   candle_shape                ✅ HELPS                 +0.90   6 of 6                +0.31   5 of 6                
   divergence                  ✅ HELPS                 +0.65   5 of 6                +0.47   5 of 6                
   candles_with_volume         ➖ no real difference    +0.42   4 of 6                +0.66   5 of 6                
   candles_wide_range          ➖ no real difference    +0.11   3 of 6                +0.96   5 of 6                
   candles_three_bar_4         ➖ no real difference    +0.61   6 of 6                +0.47   4 of 6                
   price_gap                   ➖ no real difference    +0.20   3 of 6                +0.79   6 of 6                
   fed_press                   ➖ no real difference    -0.91   0 of 6                +1.88   5 of 6                
   candles_five_bar            ➖ no real difference    +0.17   4 of 6                +0.73   5 of 6                
   fib_pullback                ➖ no real difference    +0.40   5 of 6                +0.43   4 of 6                
   news_tone                   ➖ no real difference    -1.80   1 of 6                +2.62   5 of 6                
   v_reversal                  ➖ no real difference    +0.28   4 of 6                +0.47   5 of 6                
   realized_variance           ➖ no real difference    +0.04   4 of 6                +0.68   5 of 6                
   macro_daily                 ➖ no real difference    -0.33   2 of 6                +0.98   5 of 6                
   ichimoku                    ➖ no real difference    -0.54   1 of 6                +1.09   5 of 6                
   candles_failed              ➖ no real difference    +0.13   4 of 6                +0.36   5 of 6                
   gold_clock                  ➖ no real difference    +0.20   4 of 6                +0.27   4 of 6                
   candles_three_rare          ➖ no real difference    +0.22   4 of 6                +0.17   5 of 6                
   gold_cousins                ➖ no real difference    -0.60   2 of 6                +0.94   4 of 6                
   pitchfork                   ➖ no real difference    -0.02   3 of 6                +0.34   5 of 6                
   candles_marubozu            ➖ no real difference    +0.02   2 of 6                +0.28   5 of 6                
   fed_speakers                ➖ no real difference    +0.52   6 of 6                -0.34   4 of 6                
   darvas_box                  ➖ no real difference    -0.53   1 of 6                +0.70   5 of 6                
   quasimodo                   ➖ no real difference    +0.13   5 of 6                -0.03   2 of 6                
   week_open                   ➖ no real difference    -0.75   1 of 6                +0.79   5 of 6                
   candles_matching            ➖ no real difference    +0.21   5 of 6                -0.21   2 of 6                
   volume_spike                ➖ no real difference    -0.22   3 of 6                +0.21   4 of 6                
   week_month_levels           ➖ no real difference    -0.07   2 of 6                -0.02   3 of 6                
   candles_tower               ➖ no real difference    -0.46   0 of 6                +0.36   4 of 6                
   narrow_range                ➖ no real difference    -0.39   1 of 6                +0.22   5 of 6                
   candles_trap_2              ➖ no real difference    -0.14   1 of 6                -0.03   5 of 6                
   chart_new_8                 ➖ no real difference    -0.46   2 of 6                +0.28   4 of 6                
   harmonic_xabcd              ➖ no real difference    -0.10   4 of 6                -0.16   2 of 6                
   candles_rare_5              ➖ no real difference    -0.22   2 of 6                -0.05   4 of 6                
   liquidity_sweep             ➖ no real difference    -0.18   2 of 6                -0.12   3 of 6                
   news_times                  ➖ no real difference    -0.51   0 of 6                +0.19   4 of 6                
   candles_price_action_3      ➖ no real difference    -0.05   3 of 6                -0.27   2 of 6                
   candles_neck_lines          ➖ no real difference    -0.05   2 of 6                -0.35   2 of 6                
   fed_minutes                 ➖ no real difference    -0.88   0 of 6                +0.39   5 of 6                
   candles_outside_bar         ➖ no real difference    -0.01   2 of 6                -0.72   1 of 6                
   three_line_break            ➖ no real difference    -0.50   2 of 6                -0.26   3 of 6                
   chart_12                    ❌ worse                 -0.33   1 of 6                -0.62   1 of 6                
   expectations_daily          ➖ no real difference    +0.36   5 of 6                -1.58   0 of 6                
   session                     ➖ no real difference    -1.20   0 of 6                -0.16   3 of 6                
   round_numbers               ➖ no real difference    -0.90   2 of 6                -0.55   2 of 6                
   news_uncertainty            ➖ no real difference    -2.57   0 of 6                +0.73   5 of 6                
   order_block                 ➖ no real difference    -1.76   0 of 6                -0.13   2 of 6                
   fed_testimony               ❌ worse                 -1.18   0 of 6                -0.81   1 of 6                
   us_holidays                 ❌ worse                 -0.43   1 of 6                -1.65   0 of 6                
   wiki_attention              ➖ no real difference    -1.83   0 of 6                -1.25   2 of 6                
   wiki_world                  ➖ no real difference    -2.70   0 of 6                -0.68   2 of 6                
   fear_greed_yesterday        ❌ worse                 -2.43   0 of 3                -1.54   0 of 3                
   fed_expected                ❌ worse                 -1.21   0 of 3                -3.08   0 of 3                
   fed_words                   ❌ worse                 -1.09   1 of 6                -3.43   0 of 6                
   news_volume                 ❌ worse                 -2.94   0 of 3                -1.76   0 of 3                
   fed_surprise                ❌ worse                 -4.00   0 of 3                -2.18   0 of 3                

🏆 SCOREBOARD · GOLD · 1h, 3h · the model now: 53.6% on 2025, 52.2% on 2026
   idea                        result                  2025 (points, runs better)    2026 (points, runs better)    
   volume_spike                ➖ no real difference    +2.39   6 of 6                -0.46   3 of 6                
   realized_variance           ➖ no real difference    +2.10   6 of 6                -0.21   3 of 6                
   fib_pullback                ➖ no real difference    +1.20   4 of 6                +0.54   4 of 6                
   session                     ➖ no real difference    +0.80   5 of 6                +0.63   3 of 6                
   three_line_break            ➖ no real difference    +1.02   4 of 6                +0.37   3 of 6                
   candles_neck_lines          ➖ no real difference    +1.70   5 of 6                -0.43   2 of 6                
   trailing_stops              ➖ no real difference    -0.00   2 of 6                +1.16   5 of 6                
   candles_three_rare          ➖ no real difference    +0.48   4 of 6                +0.61   5 of 6                
   three_drives                ➖ no real difference    +0.44   4 of 6                +0.57   4 of 6                
   wick_pressure               ➖ no real difference    +0.71   4 of 6                +0.24   4 of 6                
   candle_shape                ➖ no real difference    +0.96   5 of 6                -0.19   3 of 6                
   volume_profile              ➖ no real difference    +1.32   6 of 6                -0.65   2 of 6                
   quasimodo                   ➖ no real difference    +0.69   5 of 6                -0.06   3 of 6                
   crypto_winners_5            ➖ no real difference    +2.70   5 of 6                -2.09   0 of 6                
   session_moves               ➖ no real difference    +0.89   5 of 6                -0.28   2 of 6                
   abcd_harmonic               ➖ no real difference    +1.02   5 of 6                -0.43   2 of 6                
   pivot_points                ➖ no real difference    +0.67   5 of 6                -0.33   2 of 6                
   harmonic_xabcd              ➖ no real difference    -0.16   3 of 6                +0.47   5 of 6                
   us_holidays                 ➖ no real difference    +0.11   3 of 6                +0.15   3 of 6                
   candles_with_volume         ➖ no real difference    +1.59   6 of 6                -1.36   0 of 6                
   fed_decision                ➖ no real difference    +1.14   4 of 6                -0.95   2 of 6                
   ichimoku                    ➖ no real difference    +0.24   4 of 6                -0.10   3 of 6                
   gold_clock                  ➖ no real difference    +1.40   4 of 6                -1.34   2 of 6                
   fed_testimony               ➖ no real difference    +0.53   4 of 6                -0.48   2 of 6                
   candles_five_bar            ➖ no real difference    +0.50   4 of 6                -0.47   2 of 6                
   trend_or_chop               ➖ no real difference    +0.76   5 of 6                -0.75   2 of 6                
   divergence                  ➖ no real difference    +1.27   6 of 6                -1.52   1 of 6                
   candles_trap_2              ➖ no real difference    -0.29   3 of 6                +0.02   4 of 6                
   chart_new_8                 ➖ no real difference    -1.23   1 of 6                +0.95   5 of 6                
   narrow_range                ➖ no real difference    +1.59   5 of 6                -1.98   0 of 6                
   news_times                  ➖ no real difference    -0.17   4 of 6                -0.22   2 of 6                
   market_structure            ➖ no real difference    -0.07   2 of 6                -0.38   3 of 6                
   candles_matching            ➖ no real difference    +0.51   5 of 6                -1.06   1 of 6                
   candles_wide_range          ➖ no real difference    +0.23   3 of 6                -0.91   2 of 6                
   fed_speakers                ➖ no real difference    -0.52   2 of 6                -0.21   2 of 6                
   pitchfork                   ➖ no real difference    +0.80   5 of 6                -1.55   0 of 6                
   fed_minutes                 ➖ no real difference    +0.03   2 of 6                -0.94   1 of 6                
   renko_bricks                ➖ no real difference    +0.39   4 of 6                -1.33   1 of 6                
   fed_words                   ➖ no real difference    -0.54   2 of 6                -0.52   3 of 6                
   round_numbers               ➖ no real difference    +1.34   5 of 6                -2.46   1 of 6                
   candles_failed              ➖ no real difference    +0.00   3 of 6                -1.22   1 of 6                
   bollinger                   ➖ no real difference    +1.56   5 of 6                -2.78   0 of 6                
   week_month_levels           ➖ no real difference    -0.57   2 of 6                -0.67   3 of 6                
   chart_12                    ❌ worse                 -0.60   0 of 3                -0.71   0 of 3                
   candles_tower               ➖ no real difference    -0.26   3 of 6                -1.10   0 of 6                
   liquidity_sweep             ➖ no real difference    +0.71   3 of 6                -2.10   1 of 6                
   candles_rare_5              ➖ no real difference    -0.05   3 of 6                -1.39   0 of 6                
   candles_exhaustion          ➖ no real difference    -1.69   0 of 6                +0.10   3 of 6                
   candles_three_bar_4         ➖ no real difference    -0.90   1 of 6                -0.76   2 of 6                
   volatility_contraction      ➖ no real difference    -0.51   1 of 6                -1.18   2 of 6                
   news_uncertainty            ➖ no real difference    +0.23   4 of 6                -1.95   1 of 6                
   candles_marubozu            ➖ no real difference    -0.54   4 of 6                -1.20   0 of 6                
   candles_price_action_3      ➖ no real difference    -0.41   2 of 6                -1.40   1 of 6                
   trend_averages              ➖ no real difference    -0.73   2 of 6                -1.33   3 of 6                
   v_reversal                  ➖ no real difference    -0.22   4 of 6                -1.86   1 of 6                
   candles_outside_bar         ➖ no real difference    -1.19   1 of 6                -0.97   3 of 6                
   darvas_box                  ➖ no real difference    -1.17   1 of 6                -1.06   2 of 6                
   breakout_20                 ➖ no real difference    -2.19   1 of 6                -0.18   3 of 6                
   order_block                 ➖ no real difference    -2.00   1 of 6                -0.73   4 of 6                
   heikin_ashi                 ❌ worse                 -1.26   1 of 6                -1.57   1 of 6                
   fed_press                   ❌ worse                 -1.87   0 of 3                -1.00   0 of 3                
   price_gap                   ❌ worse                 -1.11   1 of 6                -1.93   0 of 6                
   week_open                   ❌ worse                 -1.00   0 of 3                -2.17   0 of 3                
   wiki_world                  ➖ no real difference    -2.83   0 of 6                -0.50   3 of 6                
   macd                        ➖ no real difference    -0.02   3 of 6                -3.45   0 of 6                
   fear_greed_yesterday        ❌ worse                 -2.18   1 of 6                -1.48   1 of 6                
   fed_expected                ➖ no real difference    +0.70   4 of 6                -4.45   0 of 6                
   news_volume                 ➖ no real difference    -2.74   0 of 6                -1.17   3 of 6                
   yesterday_levels            ❌ worse                 -1.37   0 of 3                -2.64   0 of 3                
   candle_streak               ❌ worse                 -2.57   0 of 3                -1.55   0 of 3                
   vwap_distance               ❌ worse                 -1.54   0 of 3                -3.24   0 of 3                
   fair_value_gap              ❌ worse                 -1.44   0 of 3                -3.38   0 of 3                
   candles_bigger              ❌ worse                 -2.36   0 of 3                -2.89   0 of 3                
   regression_channel          ❌ worse                 -2.54   0 of 3                -2.78   0 of 3                
   fed_surprise                ❌ worse                 -3.42   0 of 3                -2.66   0 of 3                
   dollar_strength             ❌ worse                 -2.57   0 of 3                -3.71   0 of 3                
   rsi                         ❌ worse                 -3.28   0 of 3                -3.27   0 of 3                
   multi_day_momentum          ❌ worse                 -4.10   0 of 3                -2.97   0 of 3                
   news_tone                   ❌ worse                 -4.75   0 of 3                -2.41   0 of 3                
   wiki_attention              ❌ worse                 -5.06   0 of 3                -2.14   0 of 3                
   expectations_daily          ❌ worse                 -3.11   0 of 3                -5.21   0 of 3                
   macro_daily                 ❌ worse                 -6.02   0 of 3                -3.70   0 of 3                
   gold_cousins                ❌ worse                 -4.28   0 of 3                -5.68   0 of 3                

🏆 SCOREBOARD · FOREX · 1h, 3h · the model now: 50.8% on 2025, 52.6% on 2026
   idea                        result                  2025 (points, runs better)    2026 (points, runs better)    
   session                     ➖ no real difference    +2.63   6 of 6                +1.14   3 of 6                
   gold_clock                  ➖ no real difference    +0.40   4 of 6                +2.54   6 of 6                
   trend_or_chop               ➖ no real difference    +1.26   3 of 6                +1.58   6 of 6                
   volume_spike                ➖ no real difference    +0.40   4 of 6                +2.42   6 of 6                
   candles_outside_bar         ➖ no real difference    -0.22   4 of 6                +2.93   5 of 6                
   trend_averages              ➖ no real difference    +3.42   6 of 6                -0.76   2 of 6                
   yesterday_levels            ➖ no real difference    +0.65   3 of 6                +1.91   5 of 6                
   crypto_winners_5            ✅ HELPS                 +1.61   5 of 6                +0.90   5 of 6                
   news_times                  ➖ no real difference    +0.18   2 of 6                +2.25   5 of 6                
   fed_testimony               ➖ no real difference    +1.83   5 of 6                +0.38   4 of 6                
   pivot_points                ➖ no real difference    +0.94   4 of 6                +0.86   3 of 6                
   candles_matching            ➖ no real difference    +0.18   4 of 6                +1.45   4 of 6                
   week_open                   ➖ no real difference    +0.79   4 of 6                +0.67   4 of 6                
   candles_bigger              ➖ no real difference    +0.88   5 of 6                +0.41   2 of 6                
   three_drives                ✅ HELPS                 +1.01   5 of 6                +0.14   5 of 6                
   candles_price_action_3      ➖ no real difference    +0.26   4 of 6                +0.82   5 of 6                
   candle_streak               ➖ no real difference    +0.39   3 of 6                +0.69   4 of 6                
   fed_press                   ➖ no real difference    +0.24   4 of 6                +0.82   4 of 6                
   ichimoku                    ➖ no real difference    -0.82   0 of 6                +1.86   5 of 6                
   candles_exhaustion          ➖ no real difference    -0.20   2 of 6                +1.18   4 of 6                
   vwap_distance               ➖ no real difference    -0.41   2 of 6                +1.39   5 of 6                
   candle_shape                ➖ no real difference    +0.83   4 of 6                +0.12   2 of 6                
   regression_channel          ➖ no real difference    +1.22   4 of 6                -0.33   3 of 6                
   rsi                         ➖ no real difference    +0.74   4 of 6                +0.08   3 of 6                
   round_numbers               ➖ no real difference    +0.64   4 of 6                +0.17   4 of 6                
   wiki_attention              ➖ no real difference    +0.66   4 of 6                +0.08   3 of 6                
   abcd_harmonic               ➖ no real difference    -1.20   2 of 6                +1.93   5 of 6                
   multi_day_momentum          ➖ no real difference    +0.90   5 of 6                -0.21   3 of 6                
   three_line_break            ➖ no real difference    +1.23   5 of 6                -0.62   2 of 6                
   chart_new_8                 ➖ no real difference    +0.79   4 of 6                -0.20   3 of 6                
   candles_neck_lines          ➖ no real difference    +0.16   4 of 6                +0.38   3 of 6                
   liquidity_sweep             ➖ no real difference    -0.49   1 of 6                +1.03   4 of 6                
   volume_profile              ➖ no real difference    +0.45   3 of 6                -0.09   3 of 6                
   fed_minutes                 ➖ no real difference    -0.39   1 of 6                +0.74   5 of 6                
   candles_failed              ➖ no real difference    -0.96   1 of 6                +1.28   4 of 6                
   heikin_ashi                 ➖ no real difference    +0.83   3 of 6                -0.52   2 of 6                
   realized_variance           ➖ no real difference    -0.00   2 of 6                +0.23   2 of 6                
   candles_tower               ➖ no real difference    -0.32   2 of 6                +0.54   3 of 6                
   trailing_stops              ➖ no real difference    +0.94   3 of 6                -0.75   3 of 6                
   candles_three_rare          ➖ no real difference    -0.24   4 of 6                +0.27   4 of 6                
   chart_12                    ➖ no real difference    +0.44   3 of 6                -0.41   3 of 6                
   quasimodo                   ➖ no real difference    -0.78   2 of 6                +0.60   3 of 6                
   candles_marubozu            ➖ no real difference    -0.69   1 of 6                +0.35   3 of 6                
   narrow_range                ➖ no real difference    +0.12   3 of 6                -0.46   2 of 6                
   renko_bricks                ➖ no real difference    -2.22   2 of 6                +1.82   4 of 6                
   session_moves               ➖ no real difference    +1.05   4 of 6                -1.56   2 of 6                
   candles_trap_2              ➖ no real difference    -1.02   1 of 6                +0.40   4 of 6                
   dollar_strength             ➖ no real difference    -0.49   2 of 6                -0.16   3 of 6                
   fed_surprise                ➖ no real difference    +0.99   4 of 6                -1.67   3 of 6                
   divergence                  ➖ no real difference    +0.69   4 of 6                -1.40   1 of 6                
   fed_decision                ➖ no real difference    -1.43   2 of 6                +0.69   4 of 6                
   candles_rare_5              ➖ no real difference    -0.60   2 of 6                -0.33   2 of 6                
   macd                        ➖ no real difference    +0.77   3 of 6                -1.73   2 of 6                
   price_gap                   ➖ no real difference    -0.50   3 of 6                -0.47   1 of 6                
   candles_three_bar_4         ➖ no real difference    -0.97   2 of 6                +0.00   4 of 6                
   fed_expected                ➖ no real difference    +1.95   4 of 6                -3.23   1 of 6                
   v_reversal                  ➖ no real difference    -1.85   2 of 6                +0.55   4 of 6                
   darvas_box                  ➖ no real difference    -0.26   3 of 6                -1.05   2 of 6                
   us_holidays                 ➖ no real difference    -1.20   3 of 6                -0.16   3 of 6                
   market_structure            ➖ no real difference    -0.32   3 of 6                -1.06   2 of 6                
   breakout_20                 ➖ no real difference    -0.83   2 of 6                -0.59   2 of 6                
   candles_five_bar            ➖ no real difference    -2.16   0 of 6                +0.71   3 of 6                
   fed_words                   ➖ no real difference    +0.48   4 of 6                -2.16   0 of 6                
   pitchfork                   ➖ no real difference    +0.20   3 of 6                -1.96   2 of 6                
   volatility_contraction      ➖ no real difference    +0.43   3 of 6                -2.26   0 of 6                
   week_month_levels           ➖ no real difference    +1.35   4 of 6                -3.23   1 of 6                
   candles_wide_range          ➖ no real difference    -0.18   3 of 6                -1.75   2 of 6                
   candles_with_volume         ➖ no real difference    -1.18   2 of 6                -0.75   3 of 6                
   fear_greed_yesterday        ➖ no real difference    -1.53   2 of 6                -0.48   2 of 6                
   harmonic_xabcd              ❌ worse                 -1.17   0 of 3                -0.97   0 of 3                
   macro_daily                 ➖ no real difference    -2.65   1 of 6                +0.46   3 of 6                
   bollinger                   ➖ no real difference    -0.11   3 of 6                -2.18   1 of 6                
   news_volume                 ➖ no real difference    +1.10   5 of 6                -3.43   0 of 6                
   fed_speakers                ➖ no real difference    -0.34   3 of 6                -2.06   1 of 6                
   news_tone                   ➖ no real difference    -0.73   2 of 6                -1.71   1 of 6                
   news_uncertainty            ➖ no real difference    -1.04   2 of 6                -1.94   2 of 6                
   fib_pullback                ❌ worse                 -1.63   0 of 3                -1.36   0 of 3                
   order_block                 ➖ no real difference    +0.58   3 of 6                -3.61   1 of 6                
   gold_cousins                ➖ no real difference    -1.56   1 of 6                -1.49   2 of 6                
   fair_value_gap              ➖ no real difference    +0.58   4 of 6                -4.19   0 of 6                
   wiki_world                  ➖ no real difference    -0.40   3 of 6                -3.24   0 of 6                
   wick_pressure               ➖ no real difference    -1.51   2 of 6                -2.32   1 of 6                
   expectations_daily          ❌ worse                 -4.16   0 of 3                -4.05   0 of 3                

   points = how much better (+) or worse (−) than the model now, when ≥ 55% sure. ✅ needs both years.
```

## 12-year check (learn up to June, predict July to December, every year)

```

📅 6 MONTHS → NEXT 6 MONTHS · GOLD · GOLD · 1h, 3h · right when ≥ 55% sure (number of sure calls)
   year   support / resistance      candle patterns           both                      both, EVERYTHING before July      both + macro_daily, EVERYTHING before July
   2015   49.9%  (8,603)            54.1%  (5,792)            51.9%  (8,404)            51.9%  (8,404)                    49.9%  (9,036)
   2016   49.0%  (9,159)            48.5%  (4,274)            49.9%  (8,818)            53.0%  (5,144)                    52.1%  (7,689)
   2017   52.4%  (8,916)            50.6%  (6,053)            51.7%  (9,018)            51.0%  (4,028)                    48.6%  (7,312)
   2018   48.1%  (9,042)            50.8%  (5,985)            47.8%  (9,212)            51.0%  (3,513)                    54.2%  (5,721)
   2019   50.7%  (9,115)            51.7%  (5,001)            49.5%  (9,044)            50.0%  (3,363)                    47.0%  (5,527)
   2020   50.4%  (8,956)            49.4%  (5,582)            51.3%  (9,108)            50.5%  (2,798)                    54.8%  (4,289)
   2021   48.1%  (8,430)            49.6%  (5,375)            49.5%  (8,432)            48.2%  (2,840)                    50.6%  (4,668)
   2022   48.6%  (9,086)            49.8%  (5,172)            48.6%  (8,549)            48.9%  (1,840)                    52.5%  (3,950)
   2023   50.5%  (8,542)            49.6%  (4,761)            52.5%  (8,403)            51.4%  (1,459)                    47.8%  (3,554)
   2024   51.3%  (9,384)            50.5%  (5,752)            52.2%  (9,187)            54.0%  (1,126)                    54.8%  (2,827)
   2025   52.0%  (9,169)            52.2%  (6,603)            52.9%  (9,526)            52.9%  (1,251)                    46.7%  (1,907)
   2026   50.5%  (6,463)            51.7%  (3,770)            52.3%  (5,810)            50.0%  (792)                      48.6%  (2,379)
   ALL    50.1%  (104,865)          50.8%  (64,120)           50.8%  (103,511)          51.2%  (36,558)                   50.7%  (58,859)           
          > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 8 of 12 years            > 50% in 6 of 12 years    
   In the last year the second half may not be finished yet, so it has fewer calls.

📅 6 MONTHS → NEXT 6 MONTHS · FOREX · EURUSD, GBPUSD, USDJPY · 1h, 3h · right when ≥ 55% sure (number of sure calls)
   year   support / resistance      candle patterns           both                      both, EVERYTHING before July      both + macro_daily, EVERYTHING before July
   2015   49.6%  (16,408)           49.8%  (10,712)           49.6%  (16,023)           49.6%  (16,023)                   49.8%  (21,274)
   2016   51.2%  (19,607)           49.9%  (9,778)            51.8%  (18,471)           50.2%  (8,569)                    49.4%  (12,971)
   2017   50.3%  (17,822)           50.7%  (7,217)            50.3%  (16,974)           50.1%  (5,244)                    50.0%  (9,693)
   2018   49.9%  (19,732)           50.6%  (9,776)            49.5%  (17,948)           49.0%  (4,052)                    51.3%  (5,646)
   2019   50.3%  (18,067)           50.5%  (9,820)            49.3%  (16,688)           51.2%  (2,982)                    50.9%  (5,336)
   2020   50.9%  (17,997)           49.4%  (8,899)            50.2%  (19,641)           51.7%  (1,845)                    52.5%  (3,889)
   2021   49.6%  (18,783)           49.6%  (9,792)            50.2%  (18,000)           46.3%  (1,891)                    51.4%  (3,743)
   2022   50.9%  (18,285)           49.7%  (10,926)           50.1%  (17,121)           50.7%  (1,172)                    46.7%  (4,269)
   2023   49.4%  (19,573)           50.6%  (12,242)           48.8%  (19,010)           48.9%  (1,256)                    55.9%  (2,803)
   2024   48.3%  (17,432)           51.1%  (11,713)           48.5%  (17,806)           50.6%  (1,047)                    45.9%  (2,634)
   2025   50.8%  (17,890)           50.4%  (9,481)            51.7%  (17,103)           46.9%  (911)                      49.1%  (1,688)
   2026   50.0%  (10,617)           51.0%  (6,286)            50.8%  (9,850)            52.3%  (618)                      56.2%  (873)
   ALL    50.1%  (212,213)          50.3%  (116,642)          50.0%  (204,635)          49.8%  (45,610)                   50.1%  (74,819)           
          > 50% in 6 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years            > 50% in 7 of 12 years    
   In the last year the second half may not be finished yet, so it has fewer calls.

📅 6 MONTHS → NEXT 6 MONTHS · GOLD · GOLD · 1h, 3h · right when ≥ 55% sure (number of sure calls)
   year   support / resistance      candle patterns           both                      both, EVERYTHING before July      both + news_uncertainty, EVERYTHING before July
   2015   49.9%  (8,603)            54.1%  (5,792)            51.9%  (8,404)            51.9%  (8,404)                    49.6%  (9,194)
   2016   49.0%  (9,159)            48.5%  (4,274)            49.9%  (8,818)            53.0%  (5,144)                    48.6%  (6,656)
   2017   52.4%  (8,916)            50.6%  (6,053)            51.7%  (9,018)            51.0%  (4,028)                    48.7%  (6,201)
   2018   48.1%  (9,042)            50.8%  (5,985)            47.8%  (9,212)            51.0%  (3,513)                    53.1%  (5,315)
   2019   50.7%  (9,115)            51.7%  (5,001)            49.5%  (9,044)            50.0%  (3,363)                    50.4%  (4,914)
   2020   50.4%  (8,956)            49.4%  (5,582)            51.3%  (9,108)            50.5%  (2,798)                    53.7%  (3,512)
   2021   48.1%  (8,430)            49.6%  (5,375)            49.5%  (8,432)            48.2%  (2,840)                    50.8%  (3,171)
   2022   48.6%  (9,086)            49.8%  (5,172)            48.6%  (8,549)            48.9%  (1,840)                    50.2%  (2,926)
   2023   50.5%  (8,542)            49.6%  (4,761)            52.5%  (8,403)            51.4%  (1,459)                    51.6%  (2,683)
   2024   51.3%  (9,384)            50.5%  (5,752)            52.2%  (9,187)            54.0%  (1,126)                    48.1%  (1,922)
   2025   52.0%  (9,169)            52.2%  (6,603)            52.9%  (9,526)            52.9%  (1,251)                    53.6%  (2,382)
   2026   50.5%  (6,463)            51.7%  (3,770)            52.3%  (5,810)            50.0%  (792)                      47.7%  (1,347)
   ALL    50.1%  (104,865)          50.8%  (64,120)           50.8%  (103,511)          51.2%  (36,558)                   50.4%  (50,223)           
          > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 8 of 12 years            > 50% in 7 of 12 years    
   In the last year the second half may not be finished yet, so it has fewer calls.

📅 6 MONTHS → NEXT 6 MONTHS · FOREX · EURUSD, GBPUSD, USDJPY · 1h, 3h · right when ≥ 55% sure (number of sure calls)
   year   support / resistance      candle patterns           both                      both, EVERYTHING before July      both + news_uncertainty, EVERYTHING before July
   2015   49.6%  (16,408)           49.8%  (10,712)           49.6%  (16,023)           49.6%  (16,023)                   48.9%  (22,008)
   2016   51.2%  (19,607)           49.9%  (9,778)            51.8%  (18,471)           50.2%  (8,569)                    50.9%  (10,155)
   2017   50.3%  (17,822)           50.7%  (7,217)            50.3%  (16,974)           50.1%  (5,244)                    50.7%  (7,096)
   2018   49.9%  (19,732)           50.6%  (9,776)            49.5%  (17,948)           49.0%  (4,052)                    51.4%  (8,412)
   2019   50.3%  (18,067)           50.5%  (9,820)            49.3%  (16,688)           51.2%  (2,982)                    52.7%  (6,439)
   2020   50.9%  (17,997)           49.4%  (8,899)            50.2%  (19,641)           51.7%  (1,845)                    47.8%  (3,760)
   2021   49.6%  (18,783)           49.6%  (9,792)            50.2%  (18,000)           46.3%  (1,891)                    51.4%  (3,499)
   2022   50.9%  (18,285)           49.7%  (10,926)           50.1%  (17,121)           50.7%  (1,172)                    49.3%  (2,358)
   2023   49.4%  (19,573)           50.6%  (12,242)           48.8%  (19,010)           48.9%  (1,256)                    51.1%  (1,988)
   2024   48.3%  (17,432)           51.1%  (11,713)           48.5%  (17,806)           50.6%  (1,047)                    45.7%  (2,388)
   2025   50.8%  (17,890)           50.4%  (9,481)            51.7%  (17,103)           46.9%  (911)                      52.0%  (1,107)
   2026   50.0%  (10,617)           51.0%  (6,286)            50.8%  (9,850)            52.3%  (618)                      49.2%  (897)
   ALL    50.1%  (212,213)          50.3%  (116,642)          50.0%  (204,635)          49.8%  (45,610)                   50.1%  (70,107)           
          > 50% in 6 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years            > 50% in 7 of 12 years    
   In the last year the second half may not be finished yet, so it has fewer calls.

📅 6 MONTHS → NEXT 6 MONTHS · GOLD · GOLD · 1h, 3h · right when ≥ 55% sure (number of sure calls)
   year   support / resistance      candle patterns           both                      both, EVERYTHING before July      both + expectations_daily, EVERYTHING before July
   2015   49.9%  (8,603)            54.1%  (5,792)            51.9%  (8,404)            51.9%  (8,404)                    49.8%  (9,155)
   2016   49.0%  (9,159)            48.5%  (4,274)            49.9%  (8,818)            53.0%  (5,144)                    50.4%  (7,224)
   2017   52.4%  (8,916)            50.6%  (6,053)            51.7%  (9,018)            51.0%  (4,028)                    43.9%  (6,597)
   2018   48.1%  (9,042)            50.8%  (5,985)            47.8%  (9,212)            51.0%  (3,513)                    52.9%  (5,825)
   2019   50.7%  (9,115)            51.7%  (5,001)            49.5%  (9,044)            50.0%  (3,363)                    47.7%  (5,076)
   2020   50.4%  (8,956)            49.4%  (5,582)            51.3%  (9,108)            50.5%  (2,798)                    53.5%  (3,994)
   2021   48.1%  (8,430)            49.6%  (5,375)            49.5%  (8,432)            48.2%  (2,840)                    50.1%  (4,473)
   2022   48.6%  (9,086)            49.8%  (5,172)            48.6%  (8,549)            48.9%  (1,840)                    52.1%  (3,226)
   2023   50.5%  (8,542)            49.6%  (4,761)            52.5%  (8,403)            51.4%  (1,459)                    51.0%  (3,624)
   2024   51.3%  (9,384)            50.5%  (5,752)            52.2%  (9,187)            54.0%  (1,126)                    52.6%  (3,039)
   2025   52.0%  (9,169)            52.2%  (6,603)            52.9%  (9,526)            52.9%  (1,251)                    49.5%  (3,152)
   2026   50.5%  (6,463)            51.7%  (3,770)            52.3%  (5,810)            50.0%  (792)                      53.2%  (2,162)
   ALL    50.1%  (104,865)          50.8%  (64,120)           50.8%  (103,511)          51.2%  (36,558)                   50.1%  (57,547)           
          > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 8 of 12 years            > 50% in 8 of 12 years    
   In the last year the second half may not be finished yet, so it has fewer calls.

📅 6 MONTHS → NEXT 6 MONTHS · FOREX · EURUSD, GBPUSD, USDJPY · 1h, 3h · right when ≥ 55% sure (number of sure calls)
   year   support / resistance      candle patterns           both                      both, EVERYTHING before July      both + expectations_daily, EVERYTHING before July
   2015   49.6%  (16,408)           49.8%  (10,712)           49.6%  (16,023)           49.6%  (16,023)                   50.2%  (20,336)
   2016   51.2%  (19,607)           49.9%  (9,778)            51.8%  (18,471)           50.2%  (8,569)                    50.1%  (13,048)
   2017   50.3%  (17,822)           50.7%  (7,217)            50.3%  (16,974)           50.1%  (5,244)                    48.8%  (11,545)
   2018   49.9%  (19,732)           50.6%  (9,776)            49.5%  (17,948)           49.0%  (4,052)                    52.0%  (6,451)
   2019   50.3%  (18,067)           50.5%  (9,820)            49.3%  (16,688)           51.2%  (2,982)                    47.2%  (5,392)
   2020   50.9%  (17,997)           49.4%  (8,899)            50.2%  (19,641)           51.7%  (1,845)                    47.0%  (5,214)
   2021   49.6%  (18,783)           49.6%  (9,792)            50.2%  (18,000)           46.3%  (1,891)                    47.9%  (4,039)
   2022   50.9%  (18,285)           49.7%  (10,926)           50.1%  (17,121)           50.7%  (1,172)                    52.2%  (2,474)
   2023   49.4%  (19,573)           50.6%  (12,242)           48.8%  (19,010)           48.9%  (1,256)                    49.8%  (2,857)
   2024   48.3%  (17,432)           51.1%  (11,713)           48.5%  (17,806)           50.6%  (1,047)                    51.1%  (2,130)
   2025   50.8%  (17,890)           50.4%  (9,481)            51.7%  (17,103)           46.9%  (911)                      52.4%  (967)
   2026   50.0%  (10,617)           51.0%  (6,286)            50.8%  (9,850)            52.3%  (618)                      50.7%  (1,561)
   ALL    50.1%  (212,213)          50.3%  (116,642)          50.0%  (204,635)          49.8%  (45,610)                   49.7%  (76,014)           
          > 50% in 6 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years            > 50% in 7 of 12 years    
   In the last year the second half may not be finished yet, so it has fewer calls.

📅 6 MONTHS → NEXT 6 MONTHS · GOLD · GOLD · 1h, 3h · right when ≥ 55% sure (number of sure calls)
   year   support / resistance      candle patterns           both                      both, EVERYTHING before July      both + fed_decision, EVERYTHING before July
   2015   49.9%  (8,603)            54.1%  (5,792)            51.9%  (8,404)            51.9%  (8,404)                    52.0%  (10,124)
   2016   49.0%  (9,159)            48.5%  (4,274)            49.9%  (8,818)            53.0%  (5,144)                    53.6%  (6,287)
   2017   52.4%  (8,916)            50.6%  (6,053)            51.7%  (9,018)            51.0%  (4,028)                    48.6%  (5,127)
   2018   48.1%  (9,042)            50.8%  (5,985)            47.8%  (9,212)            51.0%  (3,513)                    51.1%  (3,833)
   2019   50.7%  (9,115)            51.7%  (5,001)            49.5%  (9,044)            50.0%  (3,363)                    51.0%  (2,994)
   2020   50.4%  (8,956)            49.4%  (5,582)            51.3%  (9,108)            50.5%  (2,798)                    50.9%  (5,543)
   2021   48.1%  (8,430)            49.6%  (5,375)            49.5%  (8,432)            48.2%  (2,840)                    47.9%  (5,279)
   2022   48.6%  (9,086)            49.8%  (5,172)            48.6%  (8,549)            48.9%  (1,840)                    50.0%  (9,234)
   2023   50.5%  (8,542)            49.6%  (4,761)            52.5%  (8,403)            51.4%  (1,459)                    54.0%  (1,178)
   2024   51.3%  (9,384)            50.5%  (5,752)            52.2%  (9,187)            54.0%  (1,126)                    53.5%  (2,035)
   2025   52.0%  (9,169)            52.2%  (6,603)            52.9%  (9,526)            52.9%  (1,251)                    51.7%  (3,035)
   2026   50.5%  (6,463)            51.7%  (3,770)            52.3%  (5,810)            50.0%  (792)                      49.3%  (753)
   ALL    50.1%  (104,865)          50.8%  (64,120)           50.8%  (103,511)          51.2%  (36,558)                   51.0%  (55,422)           
          > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 8 of 12 years            > 50% in 8 of 12 years    
   In the last year the second half may not be finished yet, so it has fewer calls.

📅 6 MONTHS → NEXT 6 MONTHS · FOREX · EURUSD, GBPUSD, USDJPY · 1h, 3h · right when ≥ 55% sure (number of sure calls)
   year   support / resistance      candle patterns           both                      both, EVERYTHING before July      both + fed_decision, EVERYTHING before July
   2015   49.6%  (16,408)           49.8%  (10,712)           49.6%  (16,023)           49.6%  (16,023)                   48.6%  (21,922)
   2016   51.2%  (19,607)           49.9%  (9,778)            51.8%  (18,471)           50.2%  (8,569)                    49.5%  (10,905)
   2017   50.3%  (17,822)           50.7%  (7,217)            50.3%  (16,974)           50.1%  (5,244)                    51.1%  (24,364)
   2018   49.9%  (19,732)           50.6%  (9,776)            49.5%  (17,948)           49.0%  (4,052)                    45.7%  (3,803)
   2019   50.3%  (18,067)           50.5%  (9,820)            49.3%  (16,688)           51.2%  (2,982)                    46.6%  (2,498)
   2020   50.9%  (17,997)           49.4%  (8,899)            50.2%  (19,641)           51.7%  (1,845)                    50.5%  (2,615)
   2021   49.6%  (18,783)           49.6%  (9,792)            50.2%  (18,000)           46.3%  (1,891)                    49.4%  (6,591)
   2022   50.9%  (18,285)           49.7%  (10,926)           50.1%  (17,121)           50.7%  (1,172)                    50.0%  (7,424)
   2023   49.4%  (19,573)           50.6%  (12,242)           48.8%  (19,010)           48.9%  (1,256)                    52.4%  (2,728)
   2024   48.3%  (17,432)           51.1%  (11,713)           48.5%  (17,806)           50.6%  (1,047)                    49.8%  (1,621)
   2025   50.8%  (17,890)           50.4%  (9,481)            51.7%  (17,103)           46.9%  (911)                      48.6%  (2,123)
   2026   50.0%  (10,617)           51.0%  (6,286)            50.8%  (9,850)            52.3%  (618)                      50.7%  (379)
   ALL    50.1%  (212,213)          50.3%  (116,642)          50.0%  (204,635)          49.8%  (45,610)                   49.6%  (86,973)           
          > 50% in 6 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years            > 50% in 5 of 12 years    
   In the last year the second half may not be finished yet, so it has fewer calls.

📅 6 MONTHS → NEXT 6 MONTHS · GOLD · GOLD · 1h, 3h · right when ≥ 55% sure (number of sure calls)
   year   support / resistance      candle patterns           both                      both, EVERYTHING before July      both + gold_cousins, EVERYTHING before July
   2015   49.9%  (8,603)            54.1%  (5,792)            51.9%  (8,404)            51.9%  (8,404)                    50.3%  (8,881)
   2016   49.0%  (9,159)            48.5%  (4,274)            49.9%  (8,818)            53.0%  (5,144)                    49.6%  (7,143)
   2017   52.4%  (8,916)            50.6%  (6,053)            51.7%  (9,018)            51.0%  (4,028)                    50.3%  (7,403)
   2018   48.1%  (9,042)            50.8%  (5,985)            47.8%  (9,212)            51.0%  (3,513)                    52.5%  (6,173)
   2019   50.7%  (9,115)            51.7%  (5,001)            49.5%  (9,044)            50.0%  (3,363)                    49.5%  (4,382)
   2020   50.4%  (8,956)            49.4%  (5,582)            51.3%  (9,108)            50.5%  (2,798)                    54.4%  (3,872)
   2021   48.1%  (8,430)            49.6%  (5,375)            49.5%  (8,432)            48.2%  (2,840)                    50.6%  (3,137)
   2022   48.6%  (9,086)            49.8%  (5,172)            48.6%  (8,549)            48.9%  (1,840)                    48.9%  (3,752)
   2023   50.5%  (8,542)            49.6%  (4,761)            52.5%  (8,403)            51.4%  (1,459)                    52.1%  (2,671)
   2024   51.3%  (9,384)            50.5%  (5,752)            52.2%  (9,187)            54.0%  (1,126)                    55.0%  (2,350)
   2025   52.0%  (9,169)            52.2%  (6,603)            52.9%  (9,526)            52.9%  (1,251)                    48.9%  (4,203)
   2026   50.5%  (6,463)            51.7%  (3,770)            52.3%  (5,810)            50.0%  (792)                      49.4%  (1,544)
   ALL    50.1%  (104,865)          50.8%  (64,120)           50.8%  (103,511)          51.2%  (36,558)                   50.8%  (55,511)           
          > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 8 of 12 years            > 50% in 7 of 12 years    
   In the last year the second half may not be finished yet, so it has fewer calls.

📅 6 MONTHS → NEXT 6 MONTHS · FOREX · EURUSD, GBPUSD, USDJPY · 1h, 3h · right when ≥ 55% sure (number of sure calls)
   year   support / resistance      candle patterns           both                      both, EVERYTHING before July      both + gold_cousins, EVERYTHING before July
   2015   49.6%  (16,408)           49.8%  (10,712)           49.6%  (16,023)           49.6%  (16,023)                   49.6%  (22,702)
   2016   51.2%  (19,607)           49.9%  (9,778)            51.8%  (18,471)           50.2%  (8,569)                    50.5%  (15,903)
   2017   50.3%  (17,822)           50.7%  (7,217)            50.3%  (16,974)           50.1%  (5,244)                    49.5%  (7,258)
   2018   49.9%  (19,732)           50.6%  (9,776)            49.5%  (17,948)           49.0%  (4,052)                    49.1%  (7,927)
   2019   50.3%  (18,067)           50.5%  (9,820)            49.3%  (16,688)           51.2%  (2,982)                    50.3%  (6,785)
   2020   50.9%  (17,997)           49.4%  (8,899)            50.2%  (19,641)           51.7%  (1,845)                    50.6%  (5,096)
   2021   49.6%  (18,783)           49.6%  (9,792)            50.2%  (18,000)           46.3%  (1,891)                    51.1%  (2,967)
   2022   50.9%  (18,285)           49.7%  (10,926)           50.1%  (17,121)           50.7%  (1,172)                    50.6%  (3,241)
   2023   49.4%  (19,573)           50.6%  (12,242)           48.8%  (19,010)           48.9%  (1,256)                    50.7%  (2,452)
   2024   48.3%  (17,432)           51.1%  (11,713)           48.5%  (17,806)           50.6%  (1,047)                    50.8%  (2,431)
   2025   50.8%  (17,890)           50.4%  (9,481)            51.7%  (17,103)           46.9%  (911)                      51.3%  (2,883)
   2026   50.0%  (10,617)           51.0%  (6,286)            50.8%  (9,850)            52.3%  (618)                      47.7%  (470)
   ALL    50.1%  (212,213)          50.3%  (116,642)          50.0%  (204,635)          49.8%  (45,610)                   50.1%  (80,115)           
          > 50% in 6 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years            > 50% in 8 of 12 years    
   In the last year the second half may not be finished yet, so it has fewer calls.

📅 6 MONTHS → NEXT 6 MONTHS · GOLD · GOLD · 1h, 3h · right when ≥ 55% sure (number of sure calls)
   year   support / resistance      candle patterns           both                      both, EVERYTHING before July      both + fed_expected, EVERYTHING before July
   2015   49.9%  (8,603)            54.1%  (5,792)            51.9%  (8,404)            51.9%  (8,404)                    48.5%  (9,389)
   2016   49.0%  (9,159)            48.5%  (4,274)            49.9%  (8,818)            53.0%  (5,144)                    51.7%  (7,201)
   2017   52.4%  (8,916)            50.6%  (6,053)            51.7%  (9,018)            51.0%  (4,028)                    47.0%  (6,208)
   2018   48.1%  (9,042)            50.8%  (5,985)            47.8%  (9,212)            51.0%  (3,513)                    48.9%  (5,939)
   2019   50.7%  (9,115)            51.7%  (5,001)            49.5%  (9,044)            50.0%  (3,363)                    48.5%  (4,729)
   2020   50.4%  (8,956)            49.4%  (5,582)            51.3%  (9,108)            50.5%  (2,798)                    48.9%  (3,984)
   2021   48.1%  (8,430)            49.6%  (5,375)            49.5%  (8,432)            48.2%  (2,840)                    48.2%  (3,896)
   2022   48.6%  (9,086)            49.8%  (5,172)            48.6%  (8,549)            48.9%  (1,840)                    51.8%  (3,067)
   2023   50.5%  (8,542)            49.6%  (4,761)            52.5%  (8,403)            51.4%  (1,459)                    49.5%  (2,723)
   2024   51.3%  (9,384)            50.5%  (5,752)            52.2%  (9,187)            54.0%  (1,126)                    49.1%  (4,384)
   2025   52.0%  (9,169)            52.2%  (6,603)            52.9%  (9,526)            52.9%  (1,251)                    55.0%  (3,767)
   2026   50.5%  (6,463)            51.7%  (3,770)            52.3%  (5,810)            50.0%  (792)                      50.0%  (2,577)
   ALL    50.1%  (104,865)          50.8%  (64,120)           50.8%  (103,511)          51.2%  (36,558)                   49.5%  (57,864)           
          > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 8 of 12 years            > 50% in 3 of 12 years    
   In the last year the second half may not be finished yet, so it has fewer calls.

📅 6 MONTHS → NEXT 6 MONTHS · FOREX · EURUSD, GBPUSD, USDJPY · 1h, 3h · right when ≥ 55% sure (number of sure calls)
   year   support / resistance      candle patterns           both                      both, EVERYTHING before July      both + fed_expected, EVERYTHING before July
   2015   49.6%  (16,408)           49.8%  (10,712)           49.6%  (16,023)           49.6%  (16,023)                   49.3%  (25,349)
   2016   51.2%  (19,607)           49.9%  (9,778)            51.8%  (18,471)           50.2%  (8,569)                    50.2%  (11,909)
   2017   50.3%  (17,822)           50.7%  (7,217)            50.3%  (16,974)           50.1%  (5,244)                    49.8%  (8,520)
   2018   49.9%  (19,732)           50.6%  (9,776)            49.5%  (17,948)           49.0%  (4,052)                    49.8%  (4,642)
   2019   50.3%  (18,067)           50.5%  (9,820)            49.3%  (16,688)           51.2%  (2,982)                    49.1%  (10,654)
   2020   50.9%  (17,997)           49.4%  (8,899)            50.2%  (19,641)           51.7%  (1,845)                    51.9%  (3,550)
   2021   49.6%  (18,783)           49.6%  (9,792)            50.2%  (18,000)           46.3%  (1,891)                    50.4%  (3,153)
   2022   50.9%  (18,285)           49.7%  (10,926)           50.1%  (17,121)           50.7%  (1,172)                    53.3%  (2,741)
   2023   49.4%  (19,573)           50.6%  (12,242)           48.8%  (19,010)           48.9%  (1,256)                    50.7%  (1,647)
   2024   48.3%  (17,432)           51.1%  (11,713)           48.5%  (17,806)           50.6%  (1,047)                    46.6%  (3,659)
   2025   50.8%  (17,890)           50.4%  (9,481)            51.7%  (17,103)           46.9%  (911)                      53.8%  (2,533)
   2026   50.0%  (10,617)           51.0%  (6,286)            50.8%  (9,850)            52.3%  (618)                      54.3%  (2,422)
   ALL    50.1%  (212,213)          50.3%  (116,642)          50.0%  (204,635)          49.8%  (45,610)                   50.0%  (80,779)           
          > 50% in 6 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years            > 50% in 7 of 12 years    
   In the last year the second half may not be finished yet, so it has fewer calls.

📅 6 MONTHS → NEXT 6 MONTHS · GOLD · GOLD · 1h, 3h · right when ≥ 55% sure (number of sure calls)
   year   support / resistance      candle patterns           both                      both, EVERYTHING before July      both, additive boosting (no interactions), EVERYTHING before July
   2015   49.9%  (8,603)            54.1%  (5,792)            51.9%  (8,404)            51.9%  (8,404)                    52.6%  (4,831)
   2016   49.0%  (9,159)            48.5%  (4,274)            49.9%  (8,818)            53.0%  (5,144)                    53.5%  (1,171)
   2017   52.4%  (8,916)            50.6%  (6,053)            51.7%  (9,018)            51.0%  (4,028)                    58.1%  (863)
   2018   48.1%  (9,042)            50.8%  (5,985)            47.8%  (9,212)            51.0%  (3,513)                    49.6%  (770)
   2019   50.7%  (9,115)            51.7%  (5,001)            49.5%  (9,044)            50.0%  (3,363)                    47.0%  (1,042)
   2020   50.4%  (8,956)            49.4%  (5,582)            51.3%  (9,108)            50.5%  (2,798)                    58.4%  (493)
   2021   48.1%  (8,430)            49.6%  (5,375)            49.5%  (8,432)            48.2%  (2,840)                    51.3%  (460)
   2022   48.6%  (9,086)            49.8%  (5,172)            48.6%  (8,549)            48.9%  (1,840)                    49.1%  (220)
   2023   50.5%  (8,542)            49.6%  (4,761)            52.5%  (8,403)            51.4%  (1,459)                    54.4%  (296)
   2024   51.3%  (9,384)            50.5%  (5,752)            52.2%  (9,187)            54.0%  (1,126)                    48.1%  (185)
   2025   52.0%  (9,169)            52.2%  (6,603)            52.9%  (9,526)            52.9%  (1,251)                    60.2%  (83)
   2026   50.5%  (6,463)            51.7%  (3,770)            52.3%  (5,810)            50.0%  (792)                      45.2%  (84)
   ALL    50.1%  (104,865)          50.8%  (64,120)           50.8%  (103,511)          51.2%  (36,558)                   52.5%  (10,498)           
          > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 8 of 12 years            > 50% in 7 of 12 years    
   In the last year the second half may not be finished yet, so it has fewer calls.

📅 6 MONTHS → NEXT 6 MONTHS · FOREX · EURUSD, GBPUSD, USDJPY · 1h, 3h · right when ≥ 55% sure (number of sure calls)
   year   support / resistance      candle patterns           both                      both, EVERYTHING before July      both, additive boosting (no interactions), EVERYTHING before July
   2015   49.6%  (16,408)           49.8%  (10,712)           49.6%  (16,023)           49.6%  (16,023)                   49.6%  (7,193)
   2016   51.2%  (19,607)           49.9%  (9,778)            51.8%  (18,471)           50.2%  (8,569)                    51.1%  (593)
   2017   50.3%  (17,822)           50.7%  (7,217)            50.3%  (16,974)           50.1%  (5,244)                    48.8%  (252)
   2018   49.9%  (19,732)           50.6%  (9,776)            49.5%  (17,948)           49.0%  (4,052)                    51.9%  (108)
   2019   50.3%  (18,067)           50.5%  (9,820)            49.3%  (16,688)           51.2%  (2,982)                    never sure
   2020   50.9%  (17,997)           49.4%  (8,899)            50.2%  (19,641)           51.7%  (1,845)                    80.0%  (5)
   2021   49.6%  (18,783)           49.6%  (9,792)            50.2%  (18,000)           46.3%  (1,891)                    63.8%  (58)
   2022   50.9%  (18,285)           49.7%  (10,926)           50.1%  (17,121)           50.7%  (1,172)                    0.0%  (5)
   2023   49.4%  (19,573)           50.6%  (12,242)           48.8%  (19,010)           48.9%  (1,256)                    69.2%  (13)
   2024   48.3%  (17,432)           51.1%  (11,713)           48.5%  (17,806)           50.6%  (1,047)                    never sure
   2025   50.8%  (17,890)           50.4%  (9,481)            51.7%  (17,103)           46.9%  (911)                      never sure
   2026   50.0%  (10,617)           51.0%  (6,286)            50.8%  (9,850)            52.3%  (618)                      100.0%  (3)
   ALL    50.1%  (212,213)          50.3%  (116,642)          50.0%  (204,635)          49.8%  (45,610)                   49.8%  (8,230)            
          > 50% in 6 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years            > 50% in 6 of 12 years    
   In the last year the second half may not be finished yet, so it has fewer calls.

📅 6 MONTHS → NEXT 6 MONTHS · GOLD · GOLD · 1h, 3h · right when ≥ 55% sure (number of sure calls)
   year   support / resistance      candle patterns           both                      both, EVERYTHING before July      both, extra trees + boosting blend, EVERYTHING before July
   2015   49.9%  (8,603)            54.1%  (5,792)            51.9%  (8,404)            51.9%  (8,404)                    52.0%  (5,899)
   2016   49.0%  (9,159)            48.5%  (4,274)            49.9%  (8,818)            53.0%  (5,144)                    54.4%  (3,352)
   2017   52.4%  (8,916)            50.6%  (6,053)            51.7%  (9,018)            51.0%  (4,028)                    51.6%  (2,622)
   2018   48.1%  (9,042)            50.8%  (5,985)            47.8%  (9,212)            51.0%  (3,513)                    51.9%  (2,359)
   2019   50.7%  (9,115)            51.7%  (5,001)            49.5%  (9,044)            50.0%  (3,363)                    50.2%  (2,207)
   2020   50.4%  (8,956)            49.4%  (5,582)            51.3%  (9,108)            50.5%  (2,798)                    54.8%  (1,746)
   2021   48.1%  (8,430)            49.6%  (5,375)            49.5%  (8,432)            48.2%  (2,840)                    45.9%  (1,677)
   2022   48.6%  (9,086)            49.8%  (5,172)            48.6%  (8,549)            48.9%  (1,840)                    51.3%  (889)
   2023   50.5%  (8,542)            49.6%  (4,761)            52.5%  (8,403)            51.4%  (1,459)                    53.2%  (722)
   2024   51.3%  (9,384)            50.5%  (5,752)            52.2%  (9,187)            54.0%  (1,126)                    52.8%  (618)
   2025   52.0%  (9,169)            52.2%  (6,603)            52.9%  (9,526)            52.9%  (1,251)                    60.8%  (704)
   2026   50.5%  (6,463)            51.7%  (3,770)            52.3%  (5,810)            50.0%  (792)                      49.1%  (456)
   ALL    50.1%  (104,865)          50.8%  (64,120)           50.8%  (103,511)          51.2%  (36,558)                   52.1%  (23,251)           
          > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 8 of 12 years            > 50% in 10 of 12 years   
   In the last year the second half may not be finished yet, so it has fewer calls.

📅 6 MONTHS → NEXT 6 MONTHS · FOREX · EURUSD, GBPUSD, USDJPY · 1h, 3h · right when ≥ 55% sure (number of sure calls)
   year   support / resistance      candle patterns           both                      both, EVERYTHING before July      both, extra trees + boosting blend, EVERYTHING before July
   2015   49.6%  (16,408)           49.8%  (10,712)           49.6%  (16,023)           49.6%  (16,023)                   49.9%  (10,768)
   2016   51.2%  (19,607)           49.9%  (9,778)            51.8%  (18,471)           50.2%  (8,569)                    52.3%  (4,250)
   2017   50.3%  (17,822)           50.7%  (7,217)            50.3%  (16,974)           50.1%  (5,244)                    50.3%  (2,404)
   2018   49.9%  (19,732)           50.6%  (9,776)            49.5%  (17,948)           49.0%  (4,052)                    46.9%  (2,040)
   2019   50.3%  (18,067)           50.5%  (9,820)            49.3%  (16,688)           51.2%  (2,982)                    51.3%  (1,210)
   2020   50.9%  (17,997)           49.4%  (8,899)            50.2%  (19,641)           51.7%  (1,845)                    51.9%  (702)
   2021   49.6%  (18,783)           49.6%  (9,792)            50.2%  (18,000)           46.3%  (1,891)                    43.3%  (617)
   2022   50.9%  (18,285)           49.7%  (10,926)           50.1%  (17,121)           50.7%  (1,172)                    40.6%  (470)
   2023   49.4%  (19,573)           50.6%  (12,242)           48.8%  (19,010)           48.9%  (1,256)                    46.4%  (405)
   2024   48.3%  (17,432)           51.1%  (11,713)           48.5%  (17,806)           50.6%  (1,047)                    52.2%  (253)
   2025   50.8%  (17,890)           50.4%  (9,481)            51.7%  (17,103)           46.9%  (911)                      48.0%  (254)
   2026   50.0%  (10,617)           51.0%  (6,286)            50.8%  (9,850)            52.3%  (618)                      59.5%  (163)
   ALL    50.1%  (212,213)          50.3%  (116,642)          50.0%  (204,635)          49.8%  (45,610)                   49.9%  (23,536)           
          > 50% in 6 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years            > 50% in 6 of 12 years    
   In the last year the second half may not be finished yet, so it has fewer calls.

📅 6 MONTHS → NEXT 6 MONTHS · GOLD · GOLD · 1h, 3h · right when ≥ 55% sure (number of sure calls)
   year   support / resistance      candle patterns           both                      both, EVERYTHING before July      both, extra trees + additive blend, EVERYTHING before July
   2015   49.9%  (8,603)            54.1%  (5,792)            51.9%  (8,404)            51.9%  (8,404)                    54.5%  (2,567)
   2016   49.0%  (9,159)            48.5%  (4,274)            49.9%  (8,818)            53.0%  (5,144)                    56.9%  (934)
   2017   52.4%  (8,916)            50.6%  (6,053)            51.7%  (9,018)            51.0%  (4,028)                    57.2%  (778)
   2018   48.1%  (9,042)            50.8%  (5,985)            47.8%  (9,212)            51.0%  (3,513)                    56.1%  (776)
   2019   50.7%  (9,115)            51.7%  (5,001)            49.5%  (9,044)            50.0%  (3,363)                    51.7%  (999)
   2020   50.4%  (8,956)            49.4%  (5,582)            51.3%  (9,108)            50.5%  (2,798)                    55.9%  (426)
   2021   48.1%  (8,430)            49.6%  (5,375)            49.5%  (8,432)            48.2%  (2,840)                    52.7%  (319)
   2022   48.6%  (9,086)            49.8%  (5,172)            48.6%  (8,549)            48.9%  (1,840)                    55.3%  (123)
   2023   50.5%  (8,542)            49.6%  (4,761)            52.5%  (8,403)            51.4%  (1,459)                    54.4%  (180)
   2024   51.3%  (9,384)            50.5%  (5,752)            52.2%  (9,187)            54.0%  (1,126)                    51.2%  (123)
   2025   52.0%  (9,169)            52.2%  (6,603)            52.9%  (9,526)            52.9%  (1,251)                    50.7%  (144)
   2026   50.5%  (6,463)            51.7%  (3,770)            52.3%  (5,810)            50.0%  (792)                      55.8%  (138)
   ALL    50.1%  (104,865)          50.8%  (64,120)           50.8%  (103,511)          51.2%  (36,558)                   54.8%  (7,507)            
          > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 8 of 12 years            > 50% in 12 of 12 years   
   In the last year the second half may not be finished yet, so it has fewer calls.

📅 6 MONTHS → NEXT 6 MONTHS · FOREX · EURUSD, GBPUSD, USDJPY · 1h, 3h · right when ≥ 55% sure (number of sure calls)
   year   support / resistance      candle patterns           both                      both, EVERYTHING before July      both, extra trees + additive blend, EVERYTHING before July
   2015   49.6%  (16,408)           49.8%  (10,712)           49.6%  (16,023)           49.6%  (16,023)                   50.6%  (4,995)
   2016   51.2%  (19,607)           49.9%  (9,778)            51.8%  (18,471)           50.2%  (8,569)                    56.3%  (631)
   2017   50.3%  (17,822)           50.7%  (7,217)            50.3%  (16,974)           50.1%  (5,244)                    49.2%  (313)
   2018   49.9%  (19,732)           50.6%  (9,776)            49.5%  (17,948)           49.0%  (4,052)                    39.7%  (189)
   2019   50.3%  (18,067)           50.5%  (9,820)            49.3%  (16,688)           51.2%  (2,982)                    68.8%  (16)
   2020   50.9%  (17,997)           49.4%  (8,899)            50.2%  (19,641)           51.7%  (1,845)                    never sure
   2021   49.6%  (18,783)           49.6%  (9,792)            50.2%  (18,000)           46.3%  (1,891)                    71.4%  (14)
   2022   50.9%  (18,285)           49.7%  (10,926)           50.1%  (17,121)           50.7%  (1,172)                    never sure
   2023   49.4%  (19,573)           50.6%  (12,242)           48.8%  (19,010)           48.9%  (1,256)                    never sure
   2024   48.3%  (17,432)           51.1%  (11,713)           48.5%  (17,806)           50.6%  (1,047)                    never sure
   2025   50.8%  (17,890)           50.4%  (9,481)            51.7%  (17,103)           46.9%  (911)                      never sure
   2026   50.0%  (10,617)           51.0%  (6,286)            50.8%  (9,850)            52.3%  (618)                      never sure
   ALL    50.1%  (212,213)          50.3%  (116,642)          50.0%  (204,635)          49.8%  (45,610)                   50.9%  (6,158)            
          > 50% in 6 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years            > 50% in 4 of 12 years    
   In the last year the second half may not be finished yet, so it has fewer calls.

📅 6 MONTHS → NEXT 6 MONTHS · GOLD · GOLD · 1h, 3h · right when ≥ 55% sure (number of sure calls)
   year   support / resistance      candle patterns           both                      both, EVERYTHING before July      both, three-way blend (extra trees, boosting, additive), EVERYTHING before July
   2015   49.9%  (8,603)            54.1%  (5,792)            51.9%  (8,404)            51.9%  (8,404)                    53.0%  (4,990)
   2016   49.0%  (9,159)            48.5%  (4,274)            49.9%  (8,818)            53.0%  (5,144)                    53.8%  (2,278)
   2017   52.4%  (8,916)            50.6%  (6,053)            51.7%  (9,018)            51.0%  (4,028)                    52.3%  (1,577)
   2018   48.1%  (9,042)            50.8%  (5,985)            47.8%  (9,212)            51.0%  (3,513)                    52.9%  (1,572)
   2019   50.7%  (9,115)            51.7%  (5,001)            49.5%  (9,044)            50.0%  (3,363)                    48.7%  (1,540)
   2020   50.4%  (8,956)            49.4%  (5,582)            51.3%  (9,108)            50.5%  (2,798)                    57.4%  (1,002)
   2021   48.1%  (8,430)            49.6%  (5,375)            49.5%  (8,432)            48.2%  (2,840)                    43.0%  (960)
   2022   48.6%  (9,086)            49.8%  (5,172)            48.6%  (8,549)            48.9%  (1,840)                    49.5%  (440)
   2023   50.5%  (8,542)            49.6%  (4,761)            52.5%  (8,403)            51.4%  (1,459)                    55.0%  (409)
   2024   51.3%  (9,384)            50.5%  (5,752)            52.2%  (9,187)            54.0%  (1,126)                    56.0%  (325)
   2025   52.0%  (9,169)            52.2%  (6,603)            52.9%  (9,526)            52.9%  (1,251)                    65.0%  (340)
   2026   50.5%  (6,463)            51.7%  (3,770)            52.3%  (5,810)            50.0%  (792)                      51.6%  (246)
   ALL    50.1%  (104,865)          50.8%  (64,120)           50.8%  (103,511)          51.2%  (36,558)                   52.5%  (15,679)           
          > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 8 of 12 years            > 50% in 9 of 12 years    
   In the last year the second half may not be finished yet, so it has fewer calls.

📅 6 MONTHS → NEXT 6 MONTHS · FOREX · EURUSD, GBPUSD, USDJPY · 1h, 3h · right when ≥ 55% sure (number of sure calls)
   year   support / resistance      candle patterns           both                      both, EVERYTHING before July      both, three-way blend (extra trees, boosting, additive), EVERYTHING before July
   2015   49.6%  (16,408)           49.8%  (10,712)           49.6%  (16,023)           49.6%  (16,023)                   50.0%  (8,339)
   2016   51.2%  (19,607)           49.9%  (9,778)            51.8%  (18,471)           50.2%  (8,569)                    51.5%  (2,383)
   2017   50.3%  (17,822)           50.7%  (7,217)            50.3%  (16,974)           50.1%  (5,244)                    51.9%  (1,103)
   2018   49.9%  (19,732)           50.6%  (9,776)            49.5%  (17,948)           49.0%  (4,052)                    43.9%  (855)
   2019   50.3%  (18,067)           50.5%  (9,820)            49.3%  (16,688)           51.2%  (2,982)                    48.0%  (400)
   2020   50.9%  (17,997)           49.4%  (8,899)            50.2%  (19,641)           51.7%  (1,845)                    46.9%  (239)
   2021   49.6%  (18,783)           49.6%  (9,792)            50.2%  (18,000)           46.3%  (1,891)                    47.8%  (230)
   2022   50.9%  (18,285)           49.7%  (10,926)           50.1%  (17,121)           50.7%  (1,172)                    60.7%  (84)
   2023   49.4%  (19,573)           50.6%  (12,242)           48.8%  (19,010)           48.9%  (1,256)                    45.8%  (83)
   2024   48.3%  (17,432)           51.1%  (11,713)           48.5%  (17,806)           50.6%  (1,047)                    58.0%  (50)
   2025   50.8%  (17,890)           50.4%  (9,481)            51.7%  (17,103)           46.9%  (911)                      58.8%  (34)
   2026   50.0%  (10,617)           51.0%  (6,286)            50.8%  (9,850)            52.3%  (618)                      76.9%  (26)
   ALL    50.1%  (212,213)          50.3%  (116,642)          50.0%  (204,635)          49.8%  (45,610)                   50.0%  (13,826)           
          > 50% in 6 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years    > 50% in 7 of 12 years            > 50% in 6 of 12 years    
   In the last year the second half may not be finished yet, so it has fewer calls.
```

