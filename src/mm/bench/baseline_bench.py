"""Benchmark the baseline against each rival archetype 1v1 and in mixed fields.

Every seed re-samples the market (price process, flow, latency, fees) AND every
rival's parameters AND the baseline's own parameters. Usage:
    python -m mm.bench.baseline_bench --seeds 20 --steps 6000
"""
from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np

from mm.risk.config import RiskConfig
from mm.risk.gate import RiskGate
from mm.risk.guarded import GuardedStrategy
from mm.sim.match import Match, MatchConfig
from mm.sim.metrics import summarize
from mm.sim.rivals.zoo import KINDS, make_rival
from mm.strategy.baseline.mm_baseline import BaselineMM, BaselineParams

LIMIT = 40


def make_guard(rng, params=None):
    gate = RiskGate(RiskConfig(position_limit=LIMIT, max_order_qty=12, max_notional=10**7,
                               price_band_ticks=40, max_msgs_per_sec=300, cancel_reserve=30))
    return GuardedStrategy(BaselineMM(rng, LIMIT, params, max_order_qty=12), gate), gate


def run_one(seed: int, field: list[str], steps: int, ablate: bool = False, over: dict | None = None):
    ss = np.random.SeedSequence([seed, 77])
    rs = [np.random.default_rng(s) for s in ss.spawn(len(KINDS) + 4)]
    cfg = MatchConfig.sample(rs[-1], n_steps=steps)
    agents = {k: make_rival(k, rs[i]) for i, k in enumerate(KINDS) if k in field}
    params = BaselineParams.sample(rs[-3])
    if ablate:
        params = replace(params, use_adverse=False)
    if over:
        params = replace(params, **over)
    guard, gate = make_guard(rs[-2], params)
    agents["BASELINE"] = guard
    res = Match(cfg, agents, seed).run()
    return res, gate


def aggregate(rows):
    a = np.array(rows, dtype=float)
    n = len(a)
    mean = a.mean(axis=0)
    se = a.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.zeros(a.shape[1])
    return mean, se


def bench(seeds: int, steps: int, ablate: bool = False, over: dict | None = None,
          only: list[str] | None = None) -> str:
    fields = [([k], f"1v1 vs {k}") for k in KINDS] + [
        (list(KINDS), "mixed: all 8 rivals"),
        (["as_skew", "imbalance_mm", "vpin_mm", "penny_jumper"], "mixed: 4 textbook MMs"),
        (["random_quoter", "trend", "adaptive", "flattener"], "mixed: 4 non-textbook"),
    ]
    if only:
        fields = [f for f in fields if f[1] in only]
    out = ["| field | PnL mean (±se) | PnL>0 | Sharpe | max DD | max |inv| | spread cap | carry | mo20 | uptime | rival PnL (mean) |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for field, name in fields:
        rows, rival = [], []
        for seed in range(seeds):
            res, gate = run_one(seed, field, steps, ablate, over)
            s = summarize(res.agents["BASELINE"], res.mid2)
            rows.append([s.pnl, s.sharpe, s.max_drawdown, s.inv_max_abs, s.spread_capture,
                         s.carry, s.markout[20], s.quote_uptime, float(s.pnl > 0)])
            rv = [summarize(res.agents[k], res.mid2).pnl for k in field if k in res.agents]
            rival.append(float(np.mean(rv)))
        m, se = aggregate(rows)
        out.append(f"| {name} | {m[0]:.0f} (±{se[0]:.0f}) | {m[8]*100:.0f}% | {m[1]:.2f} | {m[2]:.0f} | "
                   f"{m[3]:.0f} | {m[4]:.0f} | {m[5]:.0f} | {m[6]:.2f} | {m[7]:.2f} | {np.mean(rival):.0f} |")
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--set", nargs="*", default=[], help="override params, e.g. horizon=20 e_min=0.8")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--ablate", action="store_true", help="disable the adverse-selection model")
    a = ap.parse_args()
    over = {k: type(getattr(BaselineParams(), k))(v) for k, v in (kv.split('=') for kv in a.set)}
    print(bench(a.seeds, a.steps, a.ablate, over or None, a.only))
