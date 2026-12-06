# Problem 3 - Adversarial Market-Making Agent

**Candidate Name:** Ashvin Mavila Kannoth
**Institution & Roll Identifier:** Vellore Institute of Technology / 23BIT0152
**GitHub Repository Link:** https://github.com/NotKedrig/yubi-challenge-problem-3-ashvin-mk
**Target Commit Hash:** 632a2ece1cf6ec6c6820d209ed547540e88e981d

## 1. Problem Definition
Quote two-sided liquidity profitably against other agents without being adversely selected, inside hard risk limits, when rivals also adapt. The tournament spec (protocol, fees, limits, scoring) was not available, so every venue rule is an explicit unconfirmed assumption (`docs/ASSUMPTIONS.md`) behind an exchange-agnostic adapter boundary.

## 2. Solution Approach
A robust market maker first, exploits second. From a market maker's view: (1) the agent estimates fair value; (2) predicts how adversely each side's fill would be selected; (3) quotes only where edge exceeds that plus inventory cost, as a small ladder; (4) a risk gate approves every order; (5) an opponent model and a bandit may add bounded exploit overlays. Trade-off: edge-based no-quote loses volume but avoids toxic fills; a hard gate costs capacity but cannot be bypassed.

## 3. User Interface
CLI only: `make run` prints a PnL decomposition table (spread capture, inventory carry, fees); `make bench`, `python -m mm.bench.tournament` print leaderboards with bootstrap CIs. No dashboard.

## 4. System Architecture & Technical Approach
Fair value: scalar Kalman filter over microprice and trade prices, `x += K(z-x)`, variance `P` exposed, plus flow tilt `w*flow*spread/2`. Adverse selection: per side and horizon h in {5,20,40} steps, recursive least squares `y = s*(mid_{t+h}-mid_t) ~ w.phi` with forgetting, trained on own fills and every public trade (virtual fills). Quote edge: `e_min + max(0,-pred_worst-horizon) + z*sqrt(P) + k*u*(1+|u|)`, `u` = inventory / soft limit. Flattening is passive-first, price-aware. Opponent model: cadence (Rayleigh test), asymmetry, penny-jump rate, run signatures; naive Bayes with temperature scaling and an unknown gate; anonymous feeds degrade to market-level estimates. Controller: discounted Gaussian Thompson sampling over {base, fade, vol-lag} by volatility context, bounded exploration, sequential z-test kill, baseline always available. Hardening: randomized refresh skips, offset jitter, size noise, noisy skew curvature. Data structures: dict-of-deque book (FIFO per level, lazy heaps for best price), integer ticks/lots for exact accounting.

## 5. Invariants, Concurrency & Edge Conditions
Gate checks position including worst-case resting exposure, size, notional, price band, rate limit, self-cross, duplicate IDs; kill switches for drawdown, stale data, rejects, fill rate; any exception cancels all and latches safe mode. Hypothesis fuzzing against a venue model with reordered, duplicated and dropped acks checks true position after every step. Mutation check: 12 deliberately broken gates, all caught. Single-threaded and deterministic (one seeded `SeedSequence`). Not covered: dropped fills.

## 6. Empirical Benchmarks
Simulator (own, seeded; informed flow deliberately toxic). 20 seeds x 60 s per row, parameters re-randomized each seed. Baseline lost less than rivals but was negative in absolute terms in most fields (`docs/BASELINE_BENCH.md`); disabling the adverse-selection model made losses roughly 3-4x larger. Opponent model: accuracy 0.59 vs 0.125 chance, ECE 0.06, 80% of unseen archetypes flagged unknown, sniper mislabelled as trend. Mixed 8-rival field (10 seeds): ours +98 [-182, 342], 2nd of 9; rivals mostly -2000 to -3800. Stress: losses in one-sided flow (-1675) and price gaps (-2126), no limit breaches in any scenario. Unseen archetypes: -142 [-1280, 935], not positive. Exploit arms did not help: 200 paired seeds, fade -516 +/- 239 and controller -122 +/- 123 vs baseline-only. Hardening vs an adaptive exploiter was inconclusive (10 seeds). Self-play of 4 copies showed no oscillation (vol ratio 0.99). Docker image not built (daemon off).

## 7. Trade-Off Analysis & Scalability Limits
Python single thread; measured on 16-core Windows, Python 3.14: 50k events/s; per-event p50 7 us, p99 120 us, p99.9 224 us (Tick path p99 194 us), `docs/LATENCY.md`. At 10x event rate the O(levels) book scans and O(n) markout scan per tick dominate. Remediation: incremental best prices, per-horizon deques, separate slow learning loop from fast quoting loop, shard by instrument. Limits: single instrument, simulated rivals only, unknown fees.

## 8. AI Assistance Audit Log
Claude (Claude Code, Sonnet 5.5) wrote most code; I directed design. Real incidents (`docs/AI_AUDIT_LOG.md`): property tests that caught only 1 of 12 mutants (fixed generators); vacuous assertions in unit tests; RLS covariance windup found by a unit test; unbounded cancel retries (954 dropped cancels); period estimator returned the half-period (accuracy 14% to 58%); a test asserting the wrong calibration property.
