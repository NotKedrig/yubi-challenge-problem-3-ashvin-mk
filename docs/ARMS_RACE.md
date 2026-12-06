# Arms race and self-play (10 paired seeds x 6000 steps)

## Target vs adversarial exploiter (95% CI half-widths, paired by seed)

| target | no exploiter PnL | with exploiter PnL | exploiter damage (diff) | exploiter PnL |
|---|---|---|---|---|
| unhardened | -410 +/- 1163 | 120 +/- 442 | +530 +/- 821 | -1276 +/- 855 |
| hardened | -186 +/- 538 | -1381 +/- 2159 | -1195 +/- 1806 | -2493 +/- 2965 |

Hardening effect on exploiter damage (difference of differences): -1724 +/- 2619

## Self-play: 4 copies of the (hardened) agent against each other, no other rivals

| copies run | mean PnL per copy | max |inv| | mean |mid - fundamental| | mid vol / fundamental vol | lag-1 autocorr of mid changes |
|---|---|---|---|---|---|
| baseline | 142 +/- 507 | 32 | 21.30 | 0.99 | -0.025 |
| controller | -33 +/- 768 | 30 | 22.38 | 0.98 | -0.050 |