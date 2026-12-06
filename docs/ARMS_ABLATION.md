# Arms ablation (200 paired seeded matches x 6000 steps)

Paired: each seed gives every configuration the same market, rivals and baseline parameters.
Differences are vs baseline-only; +/- is a 95% confidence half-width over seeds.

| config | PnL mean | +/- | diff vs base | +/- | seeds better |
|---|---|---|---|---|---|
| base | 161.0 | 147.7 | - | - | - |
| fade | -355.4 | 267.3 | -516.4 | 239.3 | 59/200 |
| vol_lag | 153.7 | 164.8 | -7.3 | 117.1 | 107/200 |
| both | -281.4 | 179.5 | -442.4 | 152.5 | 56/200 |
| controller | 39.1 | 194.5 | -121.9 | 123.3 | 98/200 |

Controller window allocation over all matches: {'base': 4935, 'fade': 1488, 'vol_lag': 1519}; arm-disable events: 0