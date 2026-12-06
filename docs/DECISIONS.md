# Design decisions

## D1. Integer ticks and lots everywhere
- Alternatives: float prices; Decimal.
- Rationale: exact accounting identity (cash + position*mark = PnL), no float drift in invariant tests, fast.
- Would change if: the venue uses non-uniform tick sizes (then keep ints but convert via a tick table in the adapter).

## D2. Strategy/adapter boundary via two ABCs and frozen event dataclasses
- Alternatives: callbacks into the strategy from the adapter; a shared mutable state object.
- Rationale: strategy is a pure function of the event stream plus a seeded rng, so replay is deterministic and the same code runs in sim, replay, and live. An import-boundary test enforces it.
- Would change if: the venue forces a push model we cannot poll; then the adapter buffers into poll().

## D3. Single `np.random.Generator` passed explicitly
- Alternatives: global `random`; per-component seeds.
- Rationale: determinism and reproducible stress runs; spawn child generators via `rng.spawn` if a component needs independence.
- Would change if: parallel workers need independent streams (use SeedSequence.spawn).

## D4. Stack proposal (pending approval)
- Python 3.12 (Docker base `python:3.12.x-slim`, digest-pinned), numpy pinned, pytest and hypothesis pinned (dev), no numba unless Phase 9 profiling shows a hot loop that matters.
- Rationale: rubric rewards correctness and rigor over raw speed; Python keeps the defense explainable.
- Would change if: spec latency budget is sub-millisecond or message rate is very high.

## D5. Simulator design (Phase 2)
- Fixed time-step loop (10 ms) driving an event heap; venue, latency, flow and agents are separate. Alternatives: pure event-driven continuous time (more realistic but harder to keep deterministic and fast).
- One `SeedSequence(seed)` spawns independent generators for the price path, the flow, latency and each rival; nothing uses global random state.
- STP policy is cancel-newest (incoming remainder dropped, resting order untouched). UNCONFIRMED against the real venue [A9].
- `ReplaceOrder` at the same price with lower qty keeps queue priority; anything else is cancel+place. The venue emits `CancelAck(old)` then `OrderAck(new)`.
- PnL math is integer in doubled-tick units (2*mid) so `PnL = spread_capture + carry - fees` holds exactly, not approximately.
- "Event" markout horizons (1/5/20) are sim steps, since one mid sample is taken per step.
- Rivals are caricatures of the Phase 1 design, so results against them are optimistic by construction; see CONSENSUS_DESIGN.md caveat 1. Mitigations: per-match random parameters, plus random-quoter, trend and adaptive rivals not derived from the tells.
- Would change if: the real spec shows a different matching rule, or quoter-identifiable feeds (then add participant ids to events).

## D6. Risk gate (Phase 3)
- Fail-closed gate between strategy and adapter; only `GuardedStrategy` is handed to adapters. Unknown fair value, malformed fields and unknown action types are rejected, never raised.
- Exposure is worst-case: pending, live, cancel-requested orders count until CancelAck; a replaced order stays counted alongside its replacement. Cost: less usable capacity right after a refresh. Alternative (release on cancel request) is unsafe because a fill can race the cancel.
- Tombstones: after CancelAck (or a second ambiguous reject) an order's exposure is kept for `cancel_grace_ns`, so fills delivered late by reordering are still covered. Must be set >= the venue's worst-case delivery skew [A13, UNCONFIRMED]. In an ordered stream it can be 0.
- A single OrderReject on an order with an outstanding cancel is ambiguous (placement or cancel refused) so it is not trusted to release exposure.
- Safety cancels (sent while a switch is tripped) are exempt from the strategy rate limit but counted. Strategy places keep `cancel_reserve` msgs/sec free so cancels always fit.
- Kill switches: drawdown (latches after 3 trips), stale data, reject storm, fill-rate, position-reconcile: escalating cool-down (x2 per trip, capped) and auto re-arm only when the condition is healthy. Internal exception latches until manual `reset()`, since gate state may be corrupt.
- Known limit: a dropped FILL is unobservable; `reconcile_position()` exists for adapters that can fetch the venue position, and trips a switch on mismatch.
- Would change if: venue guarantees ordered delivery (drop grace), or venue enforces its own limits with different semantics.

## D7. Baseline market maker (Phase 4)
- Fair value: scalar Kalman filter on microprice and trade prices (uncertainty exposed) plus a flow tilt bounded by `w_flow * half-spread`. Alternative: plain EWMA of mid (no uncertainty; kept as the fallback if Kalman misbehaves).
- Edge = required edge (`e_min`) + predicted adverse selection + z * fair-value uncertainty + inventory cost. Quote at the best price that still clears that edge, never more than one tick inside the touch (penny, not overpay).
- Adverse selection: RLS with forgetting, one model per side and per horizon, trained on the signed markout of own fills (weight 2) and of every public trade as a *virtual* fill (weight 0.5; no selection bias). The WORST predicted horizon drives the edge. Why multi-horizon: with a single 5-step horizon the baseline lost about 650 ticks per match against as_skew; with 40 steps it was about break-even, i.e. the horizon at which flow is informative is not known in advance, so we do not pick one.
- Inventory: cost `k*u*(1+|u|)`, `k` noisy per step; flattening is passive-first (reducing side moves toward the touch as urgency rises, adding side shrinks to zero); crossing the spread is a last resort and price-aware (only if the touch is within `max_cross_cost` of fair).
- The gate silently drops actions, so the quote engine trusts nothing until an OrderAck, expires unacked slots, and re-cancels retired orders at most 3 times.
- Would change if: real fees make passive edge negative (then taking arms matter more), or fills carry no markout signal.

## D8. Opponent model (Phase 5)
- Attributed vs aggregate is decided by the feed. On an anonymous feed we do NOT classify archetypes (a mixture of agents is not an archetype); we report market-level behaviour (cadence, penny-jump rate, trade-run signature) with a sufficiency flag. Tested.
- Classifier: diagonal-Gaussian naive Bayes. Chosen because it handles missing features (so partial feeds degrade instead of failing), is cheap, and is explainable in a live defense. Known flaw: double-counts correlated features, so it is overconfident; temperature scaling fitted on a validation split fixes calibration (ECE 0.21 -> 0.07).
- "Unknown" gate threshold is chosen by leave-one-class-out on validation, never by looking at the unseen archetypes used for the final test.
- Not separable from public data: a sniper (takes on book imbalance) and a trend follower (takes on price momentum) are both "non-quoting aggressive taker"; the model labels sniper as `trend` with high confidence. The class name `trend` really means that behaviour family.
- Would change if: the real feed has participant ids (then richer per-participant features) or only coarse aggregates (then only the aggregate estimates are usable).
