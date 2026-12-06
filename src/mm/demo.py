"""One-command end-to-end run: baseline behind the risk gate vs the rival zoo.

    python -m mm.demo [--seeds 10] [--steps 6000]

"Sample data" here is the deterministic simulator (seeded). Every seed re-samples the market,
the rivals' parameters and the baseline's parameters. Hard invariants are asserted on every
match (position limit, gate/venue accounting identity, exact PnL decomposition).
"""
from __future__ import annotations

import argparse
import pathlib
import time

import numpy as np

from mm.bench.baseline_bench import LIMIT, run_one
from mm.sim.exchange import Exchange  # noqa: F401  (import check)
from mm.sim.match import MatchResult
from mm.sim.metrics import decompose2, summarize
from mm.sim.rivals.zoo import KINDS


def main(seeds: int = 10, steps: int = 6000) -> str:
    t0 = time.time()
    rows = []
    for seed in range(seeds):
        res, gate = run_one(seed, list(KINDS), steps)
        rec = res.agents["BASELINE"]
        # ---- invariants ----
        assert int(np.abs(rec.pos_series).max()) <= LIMIT, "inventory ceiling breached"
        assert gate.pos.get("X", 0) == rec.pos and gate.cash == rec.cash, "gate/venue accounting mismatch"
        assert all(t.maker_owner != t.taker_owner for t in res.exchange.tape), "self-trade"
        assert len({r[3] for r in res.exchange.fill_log}) == len(res.exchange.fill_log), "double fill"
        for r in res.agents.values():
            pnl2, sp2, carry2, fees2 = decompose2(r, res.mid2)
            assert pnl2 == sp2 + carry2 - fees2, "accounting identity"
        res.exchange.book.check_invariants()
        s = summarize(rec, res.mid2)
        rows.append([s.pnl, s.sharpe, s.max_drawdown, s.inv_max_abs, s.spread_capture, s.carry,
                     np.mean([summarize(r, res.mid2).pnl for k, r in res.agents.items() if k != "BASELINE"])])
    a = np.array(rows)
    m, se = a.mean(0), a.std(0, ddof=1) / np.sqrt(len(a))
    out = ["# Demo run: baseline vs all 8 rivals + background flow", "",
           f"{seeds} seeded matches x {steps} steps (all invariants asserted on every match; hard limit {LIMIT} lots)", "",
           "| metric | mean | s.e. |", "|---|---|---|"]
    for name, i in (("baseline PnL", 0), ("Sharpe", 1), ("max drawdown", 2), ("max |inventory|", 3),
                    ("spread capture", 4), ("inventory carry", 5), ("mean rival PnL", 6)):
        out.append(f"| {name} | {m[i]:.1f} | {se[i]:.1f} |")
    out.append(f"\nPnL > 0 in {int((a[:, 0] > 0).sum())}/{seeds} matches; elapsed {time.time() - t0:.0f}s")
    text = "\n".join(out)
    pathlib.Path("results").mkdir(exist_ok=True)
    pathlib.Path("results/demo.md").write_text(text)
    return text


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=6000)
    a = ap.parse_args()
    print(main(a.seeds, a.steps))
