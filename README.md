# Adversarial market-making agent

An exchange-agnostic market maker with a risk gate it cannot bypass, an online adverse-selection model, an online opponent model, and a deterministic simulator with a zoo of rival agents. Python 3.12, numpy only at runtime.

## Run it

```
docker build -t mm . && docker run --rm mm        # end-to-end demo, ~30 s
docker run --rm mm python -m pytest -q            # full test suite
```
or, with a local Python 3.12 and `pip install -r requirements-dev.txt`:
```
make run      # demo on seeded sample data (simulator), asserts all invariants every match
make test     # unit, edge-case, invariant and property tests
make bench    # baseline vs each rival, 1v1 and mixed (slow)
make eval-opponent
```
(No `make` on Windows: run `set PYTHONPATH=src` then the `python -m ...` commands from the Makefile.)

## Execution flow

```
ExchangeAdapter.poll() -> events (book, trades, own fills, acks)
        |
GuardedStrategy.on_event(event)
   1. RiskGate.observe(event)           position/exposure/PnL/kill-switch state from events only
   2. BaselineMM.on_event(event)        fair value -> adverse-selection edge -> inventory cost -> ladder
   3. RiskGate.filter(actions)          every action is checked; rejected ones are dropped, never raised
   4. RiskGate.safety_cancels()         while a kill switch is tripped: cancel everything exposed
        |
ExchangeAdapter.submit(approved actions)
```
Any exception anywhere in steps 1-4 cancels all open orders and latches safe mode. The strategy never imports adapter code (tested).

## Layout

| path | what |
|---|---|
| `src/mm/core/` | exchange-agnostic types, `ExchangeAdapter`/`Strategy` interfaces, book view |
| `src/mm/risk/` | risk gate, kill switches, `GuardedStrategy` |
| `src/mm/strategy/baseline/` | Kalman fair value, online RLS adverse-selection model, inventory control, quote engine |
| `src/mm/opponent/` | online opponent model (attributed and anonymous feeds), classifier, evaluation |
| `src/mm/sim/` | order book, venue, latency, price process, flow, 8 rivals (+3 unseen), metrics |
| `tests/` | `unit/`, `invariant/` (book, accounting, gate property tests, gate-in-simulator) |
| `docs/` | `ASSUMPTIONS.md`, `DECISIONS.md`, `AI_AUDIT_LOG.md`, `CONSENSUS_DESIGN.md`, `BASELINE_BENCH.md`, `OPPONENT_EVAL.md` |

## Determinism
One `SeedSequence(seed)` spawns every generator (price path, flow, latency, each rival). No global random state. Same seed gives bit-identical match digests (tested).

## Status
Phases 0-11 are implemented (simulator, risk gate, baseline market maker, opponent model, exploit arms, hardening, tournament and stress harness, latency benchmark, docs). Not done: Docker image not built or verified, tournament and arms-race runs used 10 seeds, exploit arms did not beat the baseline, baseline PnL is not positive in every field. See `SUBMISSION.md` and `docs/DEFENSE.md` for details, and `docs/ASSUMPTIONS.md` for what is assumed about the unseen tournament spec.
