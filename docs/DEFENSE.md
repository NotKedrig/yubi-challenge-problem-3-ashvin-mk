# Defense preparation

Numbers below come from `docs/BASELINE_BENCH.md`, `docs/OPPONENT_EVAL.md`, `docs/ARMS_ABLATION.md`, `docs/RESULTS.md`, `docs/ARMS_RACE.md`. If a file is missing or says "not run", that experiment did not finish before submission; say so.

## 1. Likely questions

**Fair value and edge**
1. *Why a Kalman filter for fair value?* Microprice and trade prices are noisy observations of a slowly moving value; the filter gives a principled blend and, importantly, an uncertainty estimate that widens our edge when we are unsure (`fair_value.py`). Fallback is an EWMA of mid.
2. *Why microprice and a flow tilt?* Top-of-book size imbalance and signed trade flow predict the next move; the tilt is capped at `w_flow` x half-spread so a flow burst cannot drag fair value far.
3. *Why model adverse selection explicitly?* Ablating it (constant prior instead) made losses roughly 3-4x larger in every field with the same seeds (`BASELINE_BENCH.md`). It is the single most valuable component.
4. *Why RLS with forgetting rather than a bigger model?* O(d^2) per update with d=8, no offline training, adapts when the regime changes (tested: weight re-learns after a sign flip). Cheap enough for the hot path.
5. *Why three horizons and "worst wins"?* With one 5-step horizon the baseline lost ~650 per match; at 40 steps it was near break-even. The informative horizon is unknown, so we do not pick one.
6. *Why train on public trades as virtual fills?* Our own fills are selection-biased (we only get filled when the quote was attractive). Virtual fills from every public trade are unbiased and ~10x more numerous; own fills get a higher weight.
7. *How do you avoid look-ahead?* Features are measured at quote time; the target is resolved `h` steps later from the mid at that later time; nothing is trained offline.

**Risk and invariants**
8. *Can the strategy bypass the gate?* Adapters are only given `GuardedStrategy`; the strategy has no handle on the adapter. A test asserts strategy/core/risk never import `mm.sim` or `mm.adapters`.
9. *How do you know the position limit holds under reordering, drops and duplicates?* Hypothesis fuzzing against a venue model with bounded reordering, duplicated acks/fills and dropped acks, checking TRUE venue position after every step, plus a mutation check: 12 deliberately broken gates, all 12 caught after we fixed weak fuzzers.
10. *What is not covered?* A dropped FILL makes position unobservable. `reconcile_position()` exists but needs a venue position query.
11. *Why keep exposure after a CancelAck?* A fill can overtake the ack when delivery reorders; the tombstone holds exposure for `cancel_grace_ns` (must be >= venue delivery skew; unknown here).
12. *What happens on an exception?* Cancel everything we know about, latch safe mode, never raise. Latched, because gate state may be corrupt.
13. *Kill switches?* Drawdown (latches after 3), stale data, reject storm, fill rate, reconcile; escalating cool-downs, auto re-arm only when healthy.

**Opponent model and arms**
14. *Why naive Bayes?* Handles missing features, explainable, cheap. Known flaw: overconfident from correlated features, fixed by temperature scaling (ECE 0.21 -> 0.06).
15. *Accuracy?* 0.59 vs 0.125 chance on held-out configurations; 0.80 at family level (as_skew/imbalance/vpin differ only in fair value and a pull rule).
16. *What about rival types you have not seen?* The unknown gate flagged static_ladder 100% and momentum_quoter 95%, but a sniper is labelled `trend` with confidence: both are non-quoting takers and public data cannot separate their triggers. Disclosed, not hidden.
17. *What if the feed is anonymous?* We do not classify; aggregate mode reports cadence/penny-jump/run statistics with `identifiable=False` (AUC 0.92 for "fixed cadence exists"; period within 15% for 64% of windows).
18. *Why a bandit instead of rules?* Which arm helps depends on the rival mix, which we cannot know in advance. Thompson sampling with discounting adapts; an always-on baseline arm is the fallback; a sequential z-test disables an arm that is statistically worse than baseline.
19. *How do you know the exploit arms are not overfit?* Rival parameters are re-randomized every match; arms are evaluated on paired seeds with CIs; held-out archetypes (`static_ladder`, `momentum_quoter`, `sniper`, `exploiter`) were never used in development. See `ARMS_ABLATION.md` for whether the arms help at all; do not claim more than that table shows.
20. *Circularity?* The simulated rivals are my caricatures of the textbook design, so exploiting them is easier than exploiting real ones. Mitigations: randomized parameters, rivals not derived from the tells (random, trend, adaptive), and unseen archetypes.

**Performance and ops**
21. *Latency numbers?* See `docs/LATENCY.md` (single-thread Python, stated machine). If it is missing, the profile did not complete.
22. *What breaks at 10x event rate?* The Tick path does O(levels) book scans and an O(n) pending-markout scan per step; remediation: incremental best-bid/ask, per-horizon deques, separate slow learning loop from fast quoting loop, shard by instrument.
23. *Determinism?* One `SeedSequence` spawns every generator; same seed gives a bit-identical digest (tested).
24. *Why Python?* The rubric rewards correctness and defensibility; the hot path is small. Numba/Rust only if profiling justifies it.

**Failure modes**
25. *Biggest failure mode?* One-sided informed flow: we lose until the adverse-selection model adapts (see stress table).
26. *Message loss?* Nothing is assumed live until its ack; unacked slots expire, retired orders are re-cancelled at most 3 times.
27. *Reject storms?* The reject-storm switch tripped in several benchmark runs because we cancel orders that already filled; quote uptime fell to 0.79-0.91. Known, unfixed.
28. *Fees?* Simulator fees are 0/1 per lot; edge uses `maker_fee`, taker legs are only used for last-resort flattening.
29. *Self-play stability?* `ARMS_RACE.md` reports mid-price volatility ratio and lag-1 autocorrelation for 4 copies; check it before claiming "no oscillation".
30. *Is the baseline profitable?* Not in absolute terms in this deliberately toxic simulator; it loses far less than the rivals. State it plainly.

## 2. Modified-constraint drills

| change | files / parameters | what breaks |
|---|---|---|
| halve position limit | `RiskConfig.position_limit`, `LIMIT` in benches; `BaselineMM(limit=)` (inv_limit scales) | quotes shrink sooner; flatten urgency triggers earlier; no code change |
| double latency | `LatencyConfig`; `cancel_grace_ns`, `ack_timeout_ns` | unacked-slot expiry (100 ms) may fire early; raise it above 2x round trip |
| remove rival visibility | feed only BookDelta/Trade | opponent model drops to aggregate mode (already supported); arms needing attribution (skew lean) are disabled |
| taker fee | `ExchangeConfig.taker_fee`, `BaselineParams.maker_fee` | flattening by IOC costs more; raise `max_cross_cost`, lengthen passive flatten |
| second instrument | `INSTRUMENT` constant in `quote_engine.py`/`exchange.py`; gate is per-instrument already | strategy is single-instrument: needs per-instrument state, shared inventory budget |
| rate limit tightens | `RiskConfig.max_msgs_per_sec`, `cancel_reserve`; `min_gap`, `hysteresis` | more quotes dropped; raise hysteresis |
| venue enforces STP differently | `LimitOrderBook.stp`; gate self-cross check stays | none for safety |

## 3. Known weaknesses (disclose first)

1. The baseline loses money in absolute terms in the simulator (toxic flow by construction); it beats rivals only relatively.
2. All rivals are my own implementations; no real rival was ever seen. The spec was never provided, so every exchange rule is an assumption (`ASSUMPTIONS.md`: all UNCONFIRMED).
3. A lost fill is undetectable without a venue position query.
4. The opponent classifier mislabels sniper as trend and confuses the three inventory-MM variants.
5. Reject-storm trips from redundant cancels reduce quote uptime.
6. Python single-thread; no async split between learning and quoting loops yet.
7. Docker image was written but not built or run on the submission machine (daemon was off); `make run` was verified directly in Python only.
8. Some Phase 6-8 experiments may have run with fewer seeds than requested; the tables say how many.
9. Mutation testing found my first property tests were too weak; they were strengthened, but the property tests do not cover dropped fills.
