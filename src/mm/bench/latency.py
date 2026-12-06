"""Hot-path latency: market-data event -> decision -> risk gate -> order out.

Records the exact event stream our agent sees in a seeded simulator match, then replays it
through a fresh GuardedStrategy, timing every on_event call (single thread, perf_counter_ns).
    python -m mm.bench.latency [--steps 6000] [--profile]
"""
from __future__ import annotations

import argparse
import cProfile
import io
import os
import platform
import pstats
import time
from collections import defaultdict

import numpy as np

from mm.bench.baseline_bench import LIMIT
from mm.core.interfaces import Strategy
from mm.risk.config import RiskConfig
from mm.risk.gate import RiskGate
from mm.risk.guarded import GuardedStrategy
from mm.sim.match import Match, MatchConfig
from mm.sim.rivals.zoo import KINDS, make_rival
from mm.strategy.arms.armed import ArmedMM
from mm.strategy.baseline.mm_baseline import BaselineParams


class Recorder(Strategy):
    def __init__(self, inner):
        super().__init__(inner.rng); self.inner, self.events = inner, []

    def on_event(self, ev):
        self.events.append(ev)
        return self.inner.on_event(ev)


def new_agent(seed=3):
    rng = np.random.default_rng(seed)
    gate = RiskGate(RiskConfig(position_limit=LIMIT, max_order_qty=12, max_notional=10**7,
                               price_band_ticks=60, max_msgs_per_sec=300, cancel_reserve=30))
    return GuardedStrategy(ArmedMM(rng, LIMIT, replace_harden(BaselineParams.sample(rng)), 12, "controller"), gate)


def replace_harden(p):
    from dataclasses import replace
    return replace(p, harden=True)


def record(steps=6000, seed=3):
    ss = np.random.SeedSequence([seed, 1])
    rs = [np.random.default_rng(s) for s in ss.spawn(len(KINDS) + 2)]
    cfg = MatchConfig.sample(rs[-1], n_steps=steps)
    agents = {k: make_rival(k, rs[i]) for i, k in enumerate(KINDS)}
    rec = Recorder(new_agent(seed))
    agents["OURS"] = rec
    Match(cfg, agents, seed).run()
    return rec.events


def replay(events, seed=3):
    agent = new_agent(seed)
    lat = defaultdict(list)
    t_all = time.perf_counter()
    for ev in events:
        t0 = time.perf_counter_ns()
        agent.on_event(ev)
        lat[type(ev).__name__].append(time.perf_counter_ns() - t0)
    wall = time.perf_counter() - t_all
    return lat, wall


def pct(a, qs=(50, 95, 99, 99.9)):
    a = np.asarray(a) / 1000.0     # us
    return [float(np.percentile(a, q)) for q in qs]


def report(lat, wall, n_events) -> str:
    allv = np.concatenate([np.array(v) for v in lat.values()])
    L = [f"machine: {platform.processor() or platform.machine()}, {os.cpu_count()} logical cpus, "
         f"Python {platform.python_version()}, {platform.system()}; single thread",
         f"events: {n_events}, wall {wall:.2f}s, throughput {n_events / wall:,.0f} events/s", "",
         "| event type | n | p50 us | p95 us | p99 us | p99.9 us |", "|---|---|---|---|---|---|"]
    for k, v in sorted(lat.items(), key=lambda kv: -len(kv[1])):
        p = pct(v)
        L.append(f"| {k} | {len(v)} | {p[0]:.1f} | {p[1]:.1f} | {p[2]:.1f} | {p[3]:.1f} |")
    p = pct(allv)
    L.append(f"| **all** | {len(allv)} | {p[0]:.1f} | {p[1]:.1f} | {p[2]:.1f} | {p[3]:.1f} |")
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--profile", action="store_true")
    a = ap.parse_args()
    ev = record(a.steps)
    if a.profile:
        pr = cProfile.Profile()
        agent = new_agent()
        pr.enable()
        for e in ev:
            agent.on_event(e)
        pr.disable()
        s = io.StringIO()
        pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(18)
        print(s.getvalue())
    replay(ev[:2000])             # warm-up
    lat, wall = replay(ev)
    print(report(lat, wall, len(ev)))
