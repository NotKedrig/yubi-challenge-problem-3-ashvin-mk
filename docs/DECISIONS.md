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
