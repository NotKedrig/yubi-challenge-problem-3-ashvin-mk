# AI Assistance Audit Log

Only real incidents are recorded here.

## 2026-12-06, Phase 3: property tests that did not test anything
- **Wrong:** I wrote Hypothesis fuzz tests for the risk gate and reported them as proving the limits can't be breached. They passed first try.
- **Detected:** Mutation check (deliberately breaking the gate 12 ways). Only 1 of 12 broken gates failed the tests; the fuzz never reached oversized orders, resting-exposure races, rate limits or kill-switch trips.
- **Root cause:** Generated scripts were too short and mostly crossing orders that the self-cross guard blocked; no generator produced off-band or oversized orders; the "nasty reordering" regression test never filled the order it expected to breach, so the breach was unobservable.
- **Fix:** Passive-order generators, minimum script length, far-off-band and small-notional generators, targeted regression tests that end in a venue fill. Re-run: 12 of 12 broken gates caught.

## 2026-12-06, Phase 3: tests with vacuous assertions
- **Wrong:** In my first draft of `tests/unit/test_risk_gate.py` I left `or True` and `or <hedge>` in assertions and a stale-data test whose expectations contradicted the gate's own correct behaviour.
- **Detected:** Self-review after one test failed; the failing test exposed that the others were hedged.
- **Root cause:** Wrote assertions to make the test pass rather than state the intended behaviour.
- **Fix:** Rewrote the tests with exact expected states (including doubled cooldown on the second stale trip); removed the hedges.

## 2026-12-06, Phase 2: leftover junk in tests
- **Wrong:** A conservation test contained a meaningless `sum(... for s in [])` assertion and an unused dictionary; it passed while checking nothing.
- **Detected:** Self-review before commit.
- **Fix:** Replaced with a real zero-sum check on net position and cash across all fills.

## 2026-12-06, Phase 4: RLS covariance windup
- **Wrong:** My online adverse-selection model bounded the RLS covariance by rescaling the whole matrix when its trace got large. Under forgetting, directions that are not excited grow without limit, so the rescale kept shrinking the directions that were well learned.
- **Detected:** Unit test `test_rls_learns_a_linear_target_and_adapts_after_a_shift`: after a sign flip in the target, the learned weight stayed near 0 instead of moving to -1.
- **Root cause:** Global trace normalization instead of per-coordinate bounding; I never tested regime change with sparsely excited features.
- **Fix:** Clip each coordinate's variance (P scaled by `D P D` with `D_i = min(1, sqrt(delta / P_ii))`). Test passes; benchmarks were restarted so none of the reported numbers use the old code.

## 2026-12-06, Phase 4: unbounded cancel retries
- **Wrong:** Quote engine retried cancels for retiring orders forever. When an order had already filled, or the gate had dropped the action, nothing ever confirmed the cancel, so it spammed the gate (954 dropped cancels in one 6,000-step match).
- **Detected:** The gate's rejection counter in the first simulator run (`rej:unknown_order = 954`).
- **Root cause:** Assumed every cancel would eventually produce an ack or reject; the gate drops actions silently.
- **Fix:** Track remaining quantity on retiring orders, cap retries at 3, clear on fills.

## 2026-12-06, Phase 5: period estimator returned the half-period
- **Wrong:** My periodicity estimator picked the SMALLEST period whose Rayleigh strength was near the maximum, intended to "avoid multiples".
- **Detected:** Evaluation on the anonymous feed: only 19% of period estimates were within 15% of the true refresh interval; a ratio diagnostic showed most estimates were exactly 0.5x the truth.
- **Root cause:** Wrong math. For exactly periodic events every sub-multiple P/m of the true period has the same strength as P (events land on integer phases), while multiples 2P, 3P decohere. The fundamental is the LARGEST near-best period, not the smallest.
- **Fix:** Take the largest period with strength >= 0.95 * best; unit test `test_periodicity_returns_fundamental_not_subharmonic`. Within-10% accuracy rose from 14% to 58%.

## 2026-12-06, Phase 5: a test that assumed the wrong property
- **Wrong:** I wrote a test asserting temperature scaling softens a naive-Bayes classifier on independent Gaussian features. For a well-specified model with independent features it is not overconfident (fitted T = 0.9), so the test failed.
- **Detected:** The test itself.
- **Root cause:** Naive Bayes is overconfident because of correlated (double-counted) features, not in general.
- **Fix:** Rewrote the test with duplicated near-copy features, which is the real mechanism; it also checks held-out log-loss improves.
