"""Ablation: baseline-only vs each arm vs both vs the bandit controller.

Paired design: for a given seed every configuration faces the identical market, rival field
and baseline parameters, so differences are measured per seed and summarized with a 95% CI.
    python -m mm.bench.arms_ablation --seeds 60 --steps 6000
"""
from __future__ import annotations

import argparse
import os
import pathlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from mm.bench.baseline_bench import LIMIT
from mm.risk.config import RiskConfig
from mm.risk.gate import RiskGate
from mm.risk.guarded import GuardedStrategy
from mm.sim.match import Match, MatchConfig
from mm.sim.metrics import summarize
from mm.sim.rivals.zoo import KINDS, make_rival
from mm.strategy.arms.armed import ArmedMM
from mm.strategy.baseline.mm_baseline import BaselineParams

MODES = ["base", "fade", "vol_lag", "both", "controller"]


def run(args):
    seed, mode, steps = args
    ss = np.random.SeedSequence([seed, 77])
    rs = [np.random.default_rng(s) for s in ss.spawn(len(KINDS) + 4)]
    cfg = MatchConfig.sample(rs[-1], n_steps=steps)
    agents = {k: make_rival(k, rs[i]) for i, k in enumerate(KINDS)}
    params = BaselineParams.sample(rs[-3])
    gate = RiskGate(RiskConfig(position_limit=LIMIT, max_order_qty=12, max_notional=10**7,
                               price_band_ticks=40, max_msgs_per_sec=300, cancel_reserve=30))
    strat = ArmedMM(rs[-2], LIMIT, params, 12, mode)
    agents["BASELINE"] = GuardedStrategy(strat, gate)
    res = Match(cfg, agents, seed).run()
    rec = res.agents["BASELINE"]
    assert int(np.abs(rec.pos_series).max()) <= LIMIT
    s = summarize(rec, res.mid2)
    return seed, mode, s.pnl, strat.arm_windows, len([e for e in (strat.ctl.log if strat.ctl else []) if e.get("event") == "disabled"])


def ci(d):
    d = np.asarray(d, dtype=float)
    se = d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), 1.96 * se


def main(seeds: int, steps: int) -> str:
    jobs = [(s, m, steps) for s in range(seeds) for m in MODES]
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1)) as ex:
        out = list(ex.map(run, jobs, chunksize=4))
    pnl = {m: np.array([o[2] for o in sorted(out, key=lambda o: o[0]) if o[1] == m]) for m in MODES}
    lines = [f"# Arms ablation ({seeds} paired seeded matches x {steps} steps)", "",
             "Paired: each seed gives every configuration the same market, rivals and baseline parameters.",
             "Differences are vs baseline-only; +/- is a 95% confidence half-width over seeds.", "",
             "| config | PnL mean | +/- | diff vs base | +/- | seeds better |", "|---|---|---|---|---|---|"]
    for m in MODES:
        mu, h = ci(pnl[m])
        if m == "base":
            lines.append(f"| {m} | {mu:.1f} | {h:.1f} | - | - | - |")
        else:
            d = pnl[m] - pnl["base"]
            dm, dh = ci(d)
            lines.append(f"| {m} | {mu:.1f} | {h:.1f} | {dm:+.1f} | {dh:.1f} | {int((d > 0).sum())}/{seeds} |")
    cw = [o[3] for o in out if o[1] == "controller"]
    tot = {k: sum(c[k] for c in cw) for k in cw[0]}
    kills = sum(o[4] for o in out if o[1] == "controller")
    lines += ["", f"Controller window allocation over all matches: {tot}; arm-disable events: {kills}"]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=60)
    ap.add_argument("--steps", type=int, default=6000)
    a = ap.parse_args()
    text = main(a.seeds, a.steps)
    pathlib.Path("docs").mkdir(exist_ok=True)
    pathlib.Path("docs/ARMS_ABLATION.md").write_text(text)
    print(text)
