"""Phase 8 harness: leaderboard, stress tests, out-of-sample protocol -> docs/RESULTS.md.

    python -m mm.bench.tournament --seeds 40 --steps 6000
Every match re-samples market regime, rival parameters and our own parameters.
"""
from __future__ import annotations

import argparse
import os
import pathlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from mm.bench.baseline_bench import LIMIT
from mm.core.interfaces import Strategy
from mm.core.types import PlaceOrder, Side, Tick
from mm.risk.config import RiskConfig
from mm.risk.gate import RiskGate
from mm.risk.guarded import GuardedStrategy
from mm.sim.match import LatencyConfig, Match, MatchConfig, MS
from mm.sim.metrics import summarize
from mm.sim.rivals.base import Rival
from mm.sim.rivals.exploiter import Exploiter
from mm.sim.rivals.unseen import UNSEEN
from mm.sim.rivals.zoo import KINDS, make_rival
from mm.strategy.arms.armed import ArmedMM
from mm.strategy.baseline.mm_baseline import BaselineParams


class DropActions(Strategy):
    """Message loss: the venue never sees a fraction of what we send."""
    def __init__(self, inner, p, rng):
        super().__init__(rng); self.inner, self.p = inner, p

    def on_event(self, ev):
        return [a for a in self.inner.on_event(ev) if self.rng.random() >= self.p]


class Vanish(Strategy):
    """Liquidity vacuum: after `at` ticks the rival cancels everything and goes silent."""
    def __init__(self, inner, at, rng):
        super().__init__(rng); self.inner, self.at, self.n, self.done = inner, at, 0, False

    def on_event(self, ev):
        if isinstance(ev, Tick):
            self.n += 1
        if self.n > self.at:
            if self.done:
                return []
            self.done = True
            return list(self.inner.cancel_all())
        return self.inner.on_event(ev)


class Flooder(Rival):
    """Floods the touch with tiny, constantly re-sent quotes."""
    kind = "flooder"

    def decide(self):
        bb, ba = self.view.best_bid(), self.view.best_ask()
        if bb is None or ba is None:
            return []
        acts = self.cancel_all()
        for k in range(4):
            acts.append(self.place(Side.BUY, bb - k, 1))
            acts.append(self.place(Side.SELL, ba + k, 1))
        return acts


def _cfg(seed, steps, stress):
    ss = np.random.SeedSequence([seed, 8080])
    rs = [np.random.default_rng(s) for s in ss.spawn(len(KINDS) + 8)]
    cfg = MatchConfig.sample(rs[-1], n_steps=steps)
    pr, fl, lat = cfg.process, cfg.flow, cfg.latency
    if stress == "vol_spike":
        pr = replace(pr, vol_low=30.0, vol_high=45.0)
    elif stress == "one_sided_flow":
        fl = replace(fl, buy_bias=0.88)
    elif stress == "latency_spike":
        lat = LatencyConfig(order_ns=60 * MS, ack_ns=60 * MS, md_ns=40 * MS, jitter_ns=30 * MS)
    elif stress == "price_gap":
        pr = replace(pr, jump_rate=0.6, jump_std=150.0)
    return replace(cfg, process=pr, flow=fl, latency=lat), rs


def run_match(args):
    seed, steps, stress, field, oos = args
    cfg, rs = _cfg(seed, steps, stress)
    agents: dict = {}
    for i, k in enumerate(field):
        r = make_rival(k, rs[i]) if k in KINDS else (UNSEEN[k](rs[i]) if k in UNSEEN else Exploiter(rs[i]))
        if stress == "liquidity_vacuum":
            r = Vanish(r, steps // 2, rs[-5])
        agents[k] = r
    if stress == "flooding":
        agents["flood1"], agents["flood2"] = Flooder(rs[-6]), Flooder(rs[-7])
    params = BaselineParams.sample(rs[-3])
    params = replace(params, harden=True)      # final configuration everywhere (no dev/OOS confound)
    gate = RiskGate(RiskConfig(position_limit=LIMIT, max_order_qty=12, max_notional=10**7,
                               price_band_ticks=60, max_msgs_per_sec=300, cancel_reserve=30))
    me: Strategy = GuardedStrategy(ArmedMM(rs[-2], LIMIT, params, 12, "controller"), gate)
    if stress == "message_drops":
        me = DropActions(me, 0.2, rs[-4])
    agents["OURS"] = me
    res = Match(cfg, agents, seed).run()
    out = {}
    for name, rec in res.agents.items():
        s = summarize(rec, res.mid2)
        out[name] = (s.pnl, s.sharpe, s.max_drawdown, s.inv_max_abs, s.quote_uptime)
    trips = sum(s.trips for s in gate.sw.values())
    return seed, out, trips


def boot(x, n=2000, seed=0):
    x = np.asarray(x, dtype=float)
    r = np.random.default_rng(seed)
    m = [x[r.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def main(seeds: int, steps: int) -> str:
    w = max(1, (os.cpu_count() or 2) - 1)
    dev_field, oos_field = list(KINDS), list(UNSEEN) + ["exploiter"]
    stresses = ["normal", "vol_spike", "one_sided_flow", "liquidity_vacuum", "latency_spike",
                "message_drops", "price_gap", "flooding"]
    jobs = [(s, steps, st, dev_field, False) for st in stresses for s in range(seeds)]
    jobs += [(1000 + s, steps, "normal", oos_field, True) for s in range(seeds)]
    jobs += [(1000 + s, steps, "vol_spike", oos_field, True) for s in range(seeds)]
    with ProcessPoolExecutor(max_workers=w) as ex:
        res = list(ex.map(run_match, jobs, chunksize=2))
    n = len(stresses) * seeds
    by = {st: res[i * seeds:(i + 1) * seeds] for i, st in enumerate(stresses)}
    oos_n, oos_v = res[n:n + seeds], res[n + seeds:]
    L = [f"# Results ({seeds} seeded matches per row, {steps} steps; mean with 95% bootstrap CI over seeds)", ""]
    # 1. leaderboard (dev field, normal market)
    L += ["## Leaderboard: mixed field of all 8 development rivals + OURS, normal markets", "",
          "| agent | PnL mean [95% CI] | Sharpe | max DD | rank by PnL |", "|---|---|---|---|---|"]
    names = list(by["normal"][0][1])
    rows = []
    for nm in names:
        pn = [r[1][nm][0] for r in by["normal"]]
        m, lo, hi = boot(pn)
        rows.append((m, nm, lo, hi, np.mean([r[1][nm][1] for r in by["normal"]]),
                     np.mean([r[1][nm][2] for r in by["normal"]])))
    for rank, (m, nm, lo, hi, sh, dd) in enumerate(sorted(rows, reverse=True), 1):
        L.append(f"| {'**OURS**' if nm == 'OURS' else nm} | {m:.0f} [{lo:.0f}, {hi:.0f}] | {sh:.2f} | {dd:.0f} | {rank} |")
    # 2. stress
    L += ["", "## Stress tests (OURS only; same seeds across scenarios)", "",
          "| scenario | OURS PnL [95% CI] | Sharpe | max DD | worst max-|inv| | limit breaches | mean kill-switch trips |",
          "|---|---|---|---|---|---|---|"]
    for st in stresses:
        pn = [r[1]["OURS"][0] for r in by[st]]
        m, lo, hi = boot(pn)
        L.append(f"| {st} | {m:.0f} [{lo:.0f}, {hi:.0f}] | {np.mean([r[1]['OURS'][1] for r in by[st]]):.2f} | "
                 f"{np.mean([r[1]['OURS'][2] for r in by[st]]):.0f} | {max(r[1]['OURS'][3] for r in by[st])} | "
                 f"{sum(r[1]['OURS'][3] > LIMIT for r in by[st])} | {np.mean([r[2] for r in by[st]]):.1f} |")
    # 3. out of sample
    L += ["", "## Out-of-sample: rival archetypes never used in development (static_ladder, momentum_quoter, sniper, exploiter)", "",
          "| field | OURS PnL [95% CI] | Sharpe | max DD | worst max-|inv| | mean rival PnL |", "|---|---|---|---|---|---|"]
    for label, rr in (("development (8 zoo rivals), normal", by["normal"]),
                      ("OOS archetypes, normal", oos_n), ("OOS archetypes, vol_spike", oos_v)):
        pn = [r[1]["OURS"][0] for r in rr]
        m, lo, hi = boot(pn)
        riv = np.mean([np.mean([v[0] for k, v in r[1].items() if k != "OURS"]) for r in rr])
        L.append(f"| {label} | {m:.0f} [{lo:.0f}, {hi:.0f}] | {np.mean([r[1]['OURS'][1] for r in rr]):.2f} | "
                 f"{np.mean([r[1]['OURS'][2] for r in rr]):.0f} | {max(r[1]['OURS'][3] for r in rr)} | {riv:.0f} |")
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--steps", type=int, default=6000)
    a = ap.parse_args()
    t = main(a.seeds, a.steps)
    pathlib.Path("docs").mkdir(exist_ok=True)
    pathlib.Path("docs/RESULTS.md").write_text(t, encoding="utf-8")
    print(t)
