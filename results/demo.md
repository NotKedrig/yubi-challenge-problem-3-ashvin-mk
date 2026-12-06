# Demo run: baseline vs all 8 rivals + background flow

10 seeded matches x 6000 steps (all invariants asserted on every match; hard limit 40 lots)

| metric | mean | s.e. |
|---|---|---|
| baseline PnL | 36.4 | 77.7 |
| Sharpe | 0.3 | 1.2 |
| max drawdown | 223.4 | 63.0 |
| max |inventory| | 10.2 | 1.1 |
| spread capture | 77.2 | 39.4 |
| inventory carry | -40.8 | 84.8 |
| mean rival PnL | -1309.2 | 484.8 |

PnL > 0 in 6/10 matches; elapsed 21s