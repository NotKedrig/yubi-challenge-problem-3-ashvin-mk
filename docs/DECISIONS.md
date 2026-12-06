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
