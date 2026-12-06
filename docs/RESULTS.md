# Results (2 seeded matches per row, 1500 steps; mean with 95% bootstrap CI over seeds)

## Leaderboard: mixed field of all 8 development rivals + OURS, normal markets

| agent | PnL mean [95% CI] | Sharpe | max DD | rank by PnL |
|---|---|---|---|---|
| **OURS** | 24 [-16, 65] | 0.72 | 24 | 1 |
| penny_jumper | 14 [-5, 32] | 0.11 | 15 | 2 |
| imbalance_mm | 8 [0, 16] | 0.28 | 12 | 3 |
| vpin_mm | 4 [-24, 32] | 0.06 | 26 | 4 |
| as_skew | 4 [-22, 31] | 0.37 | 18 | 5 |
| adaptive | 2 [-25, 28] | -0.45 | 20 | 6 |
| random_quoter | 1 [-2, 3] | -0.50 | 4 | 7 |
| trend | -0 [-1, 0] | -0.03 | 6 | 8 |
| flattener | -12 [-24, 0] | -0.72 | 15 | 9 |

## Stress tests (OURS only; same seeds across scenarios)

| scenario | OURS PnL [95% CI] | Sharpe | max DD | worst max-|inv| | limit breaches | mean kill-switch trips |
|---|---|---|---|---|---|---|
| normal | 24 [-16, 65] | 0.72 | 24 | 13 | 0 | 0.0 |
| vol_spike | 72 [52, 93] | 1.53 | 31 | 16 | 0 | 0.0 |
| one_sided_flow | -18 [-36, 2] | -0.68 | 44 | 13 | 0 | 0.0 |
| liquidity_vacuum | 36 [-16, 90] | 0.98 | 27 | 16 | 0 | 0.0 |
| latency_spike | 13 [-6, 32] | 0.75 | 25 | 13 | 0 | 2.0 |
| message_drops | 0 [-16, 17] | 0.17 | 24 | 13 | 0 | 0.0 |
| price_gap | 85 [34, 136] | 1.34 | 30 | 13 | 0 | 0.0 |
| flooding | 20 [9, 30] | 0.43 | 29 | 14 | 0 | 0.0 |

## Out-of-sample: rival archetypes never used in development (static_ladder, momentum_quoter, sniper, exploiter)

| field | OURS PnL [95% CI] | Sharpe | max DD | worst max-|inv| | mean rival PnL |
|---|---|---|---|---|---|
| development (8 zoo rivals), normal | 24 [-16, 65] | 0.72 | 24 | 13 | 2 |
| OOS archetypes, normal | 356 [48, 664] | 3.92 | 21 | 15 | 50 |
| OOS archetypes, vol_spike | 219 [118, 320] | 2.84 | 22 | 12 | -46 |