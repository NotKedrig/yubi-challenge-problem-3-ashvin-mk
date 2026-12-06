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
