"""Arms race: our agent (unhardened vs hardened) against an exploiter, paired seeds, and
self-play of several copies of our agent.
    python -m mm.bench.arms_race --seeds 60 --steps 6000
"""
from __future__ import annotations

import argparse
import os
import pathlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from mm.bench.baseline_bench import LIMIT
from mm.risk.config import RiskConfig
from mm.risk.gate import RiskGate
from mm.risk.guarded import GuardedStrategy
from mm.sim.match import Match, MatchConfig
from mm.sim.metrics import summarize
from mm.sim.rivals.exploiter import Exploiter
from mm.sim.rivals.zoo import KINDS, make_rival
from mm.strategy.arms.armed import ArmedMM
from mm.strategy.baseline.mm_baseline import BaselineParams

FIELD = ["as_skew", "imbalance_mm", "vpin_mm", "penny_jumper"]


def guard(rng, params, mode="base"):
    gate = RiskGate(RiskConfig(position_limit=LIMIT, max_order_qty=12, max_notional=10**7,
                               price_band_ticks=40, max_msgs_per_sec=300, cancel_reserve=30))
    return GuardedStrategy(ArmedMM(rng, LIMIT, params, 12, mode), gate), gate


def run_arms_race(args):
    seed, hardened, exploiter, steps = args
    ss = np.random.SeedSequence([seed, 31])
    rs = [np.random.default_rng(s) for s in ss.spawn(len(KINDS) + 5)]
    cfg = MatchConfig.sample(rs[-1], n_steps=steps)
    agents = {k: make_rival(k, rs[i]) for i, k in enumerate(KINDS) if k in FIELD}
    params = replace(BaselineParams.sample(rs[-3]), harden=hardened)
    g, gate = guard(rs[-2], params)
    agents["TARGET"] = g
    if exploiter:
        agents["EXPLOITER"] = Exploiter(rs[-4])
    res = Match(cfg, agents, seed).run()
    s = summarize(res.agents["TARGET"], res.mid2)
    ex = summarize(res.agents["EXPLOITER"], res.mid2).pnl if exploiter else 0.0
    return seed, hardened, exploiter, s.pnl, ex, s.inv_max_abs


def run_selfplay(args):
    seed, n_copies, mode, steps = args
    ss = np.random.SeedSequence([seed, 55])
    rs = [np.random.default_rng(s) for s in ss.spawn(n_copies * 2 + 2)]
    cfg = MatchConfig.sample(rs[-1], n_steps=steps)
    agents, gates, strats = {}, [], []
    for i in range(n_copies):
        g, gate = guard(rs[i], replace(BaselineParams.sample(rs[n_copies + i]), harden=True), mode)
        agents[f"COPY{i}"] = g
        gates.append(gate)
        strats.append(g.inner)
    m = Match(cfg, agents, seed)
    res = m.run()
    fund = m.path.fundamental
    dev = np.abs(res.mid2 / 2 - fund[: len(res.mid2)])
    pnl = [summarize(res.agents[f"COPY{i}"], res.mid2).pnl for i in range(n_copies)]
    inv = max(int(np.abs(res.agents[f"COPY{i}"].pos_series).max()) for i in range(n_copies))
    mid_std = float(np.diff(res.mid2 / 2).std())
    fund_std = float(np.diff(fund).std())
    # oscillation: lag-1 autocorrelation of mid changes (strongly negative = ping-pong)
    d = np.diff(res.mid2 / 2)
    ac1 = float(np.corrcoef(d[:-1], d[1:])[0, 1]) if d.std() > 0 else 0.0
    return seed, float(np.mean(pnl)), inv, float(dev.mean()), mid_std / max(fund_std, 1e-9), ac1


def ci(d):
    d = np.asarray(d, dtype=float)
    return d.mean(), 1.96 * d.std(ddof=1) / np.sqrt(len(d))


def main(seeds: int, steps: int) -> str:
    w = max(1, (os.cpu_count() or 2) - 1)
    jobs = [(s, h, e, steps) for s in range(seeds) for h in (False, True) for e in (False, True)]
    with ProcessPoolExecutor(max_workers=w) as ex:
        rows = list(ex.map(run_arms_race, jobs, chunksize=4))
        sp = list(ex.map(run_selfplay, [(s, 4, "base", steps) for s in range(seeds)], chunksize=2))
        sp_c = list(ex.map(run_selfplay, [(s, 4, "controller", steps) for s in range(seeds)], chunksize=2))
    get = lambda h, e, i: np.array([r[i] for r in sorted(rows, key=lambda r: r[0]) if r[1] == h and r[2] == e])
    L = [f"# Arms race and self-play ({seeds} paired seeds x {steps} steps)", "",
         "## Target vs adversarial exploiter (95% CI half-widths, paired by seed)", "",
         "| target | no exploiter PnL | with exploiter PnL | exploiter damage (diff) | exploiter PnL |", "|---|---|---|---|---|"]
    for h in (False, True):
        a, b = get(h, False, 3), get(h, True, 3)
        d = b - a
        L.append(f"| {'hardened' if h else 'unhardened'} | {a.mean():.0f} +/- {ci(a)[1]:.0f} | "
                 f"{b.mean():.0f} +/- {ci(b)[1]:.0f} | {d.mean():+.0f} +/- {ci(d)[1]:.0f} | "
                 f"{get(h, True, 4).mean():.0f} +/- {ci(get(h, True, 4))[1]:.0f} |")
    dd = (get(True, True, 3) - get(True, False, 3)) - (get(False, True, 3) - get(False, False, 3))
    L += ["", f"Hardening effect on exploiter damage (difference of differences): {dd.mean():+.0f} +/- {ci(dd)[1]:.0f}", "",
          "## Self-play: 4 copies of the (hardened) agent against each other, no other rivals", "",
          "| copies run | mean PnL per copy | max |inv| | mean |mid - fundamental| | mid vol / fundamental vol | lag-1 autocorr of mid changes |",
          "|---|---|---|---|---|---|"]
    for name, data in (("baseline", sp), ("controller", sp_c)):
        a = np.array([r[1:] for r in data])
        L.append(f"| {name} | {a[:,0].mean():.0f} +/- {ci(a[:,0])[1]:.0f} | {a[:,1].max():.0f} | "
                 f"{a[:,2].mean():.2f} | {a[:,3].mean():.2f} | {a[:,4].mean():.3f} |")
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=60)
    ap.add_argument("--steps", type=int, default=6000)
    a = ap.parse_args()
    t = main(a.seeds, a.steps)
    pathlib.Path("docs/ARMS_RACE.md").write_text(t)
    print(t)
