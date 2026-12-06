# Arms ablation (4 paired seeded matches x 3000 steps)

Paired: each seed gives every configuration the same market, rivals and baseline parameters.
Differences are vs baseline-only; +/- is a 95% confidence half-width over seeds.

| config | PnL mean | +/- | diff vs base | +/- | seeds better |
|---|---|---|---|---|---|
| base | -81.4 | 66.3 | - | - | - |
| fade | -348.6 | 352.9 | -267.2 | 298.1 | 1/4 |
| vol_lag | -57.4 | 139.6 | +24.0 | 95.6 | 2/4 |
| both | -120.2 | 129.1 | -38.9 | 108.9 | 2/4 |
| controller | -24.1 | 73.8 | +57.2 | 55.9 | 3/4 |

Controller window allocation over all matches: {'base': 50, 'fade': 12, 'vol_lag': 18}; arm-disable events: 0