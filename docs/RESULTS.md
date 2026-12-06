# Results (10 seeded matches per row, 6000 steps; mean with 95% bootstrap CI over seeds)

## Leaderboard: mixed field of all 8 development rivals + OURS, normal markets

| agent | PnL mean [95% CI] | Sharpe | max DD | rank by PnL |
|---|---|---|---|---|
| trend | 2088 [1078, 3126] | 4.75 | 334 | 1 |
| **OURS** | 98 [-182, 342] | 0.77 | 317 | 2 |
| flattener | -2003 [-3609, -622] | -2.07 | 2350 | 3 |
| random_quoter | -2247 [-5230, 34] | -3.10 | 2925 | 4 |
| imbalance_mm | -2531 [-4051, -1205] | -5.43 | 2616 | 5 |
| vpin_mm | -2722 [-4563, -1152] | -4.32 | 2905 | 6 |
| as_skew | -2823 [-4518, -1411] | -5.24 | 2913 | 7 |
| penny_jumper | -3337 [-6147, -1298] | -4.51 | 3465 | 8 |
| adaptive | -3784 [-6776, -1591] | -4.54 | 3947 | 9 |

## Stress tests (OURS only; same seeds across scenarios)

| scenario | OURS PnL [95% CI] | Sharpe | max DD | worst max-|inv| | limit breaches | mean kill-switch trips |
|---|---|---|---|---|---|---|
| normal | 98 [-182, 342] | 0.77 | 317 | 17 | 0 | 0.0 |
| vol_spike | 333 [-467, 1209] | 1.52 | 627 | 21 | 0 | 0.0 |
| one_sided_flow | -1675 [-3857, 209] | -0.96 | 2652 | 21 | 0 | 0.0 |
| liquidity_vacuum | 136 [-602, 885] | 0.22 | 1254 | 28 | 0 | 0.1 |
| latency_spike | -37 [-257, 190] | -0.03 | 193 | 17 | 0 | 4.0 |
| message_drops | -242 [-472, -33] | -0.74 | 332 | 13 | 0 | 0.4 |
| price_gap | -2126 [-6500, 1935] | -0.49 | 4064 | 23 | 0 | 0.0 |
| flooding | -128 [-789, 245] | 0.77 | 371 | 25 | 0 | 0.0 |

## Out-of-sample: rival archetypes never used in development (static_ladder, momentum_quoter, sniper, exploiter)

| field | OURS PnL [95% CI] | Sharpe | max DD | worst max-|inv| | mean rival PnL |
|---|---|---|---|---|---|
| development (8 zoo rivals), normal | 98 [-182, 342] | 0.77 | 317 | 17 | -2170 |
| OOS archetypes, normal | -142 [-1280, 935] | 0.42 | 1800 | 31 | -9706 |
| OOS archetypes, vol_spike | -106 [-2659, 2786] | -0.01 | 4129 | 30 | -14734 |