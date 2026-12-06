"""Run simulator scenarios and cut labelled per-source feature windows (evaluation/training)."""
from __future__ import annotations

import numpy as np

from mm.opponent.anonymous import BookDiffer
from mm.opponent.features import FEATURES, compute_features
from mm.opponent.records import MARKET, AddRec, CancelRec, StepRec, TradeRec
from mm.sim.match import Match, MatchConfig
from mm.sim.rivals.unseen import UNSEEN
from mm.sim.rivals.zoo import KINDS, make_rival

TRAIN_KINDS = list(KINDS)


def make_agent(kind: str, rng):
    return make_rival(kind, rng) if kind in KINDS else UNSEEN[kind](rng)


def run_scenario(seed: int, kinds: list[str], steps: int = 6000, window_steps: int = 1000):
    """kinds: rivals present (one agent per entry; names are f'{kind}#{i}').
    Returns (attributed windows, anonymous windows). A window is
    (label_or_None, source, feature vector as np.array in FEATURES order)."""
    ss = np.random.SeedSequence([seed, 4242])
    rs = [np.random.default_rng(s) for s in ss.spawn(len(kinds) + 1)]
    cfg = MatchConfig.sample(rs[-1], n_steps=steps)
    agents = {f"{k}#{i}": make_agent(k, rs[i]) for i, k in enumerate(kinds)}
    adds, cancels, trades, stepr, anon = [], [], [], [], []
    differ = BookDiffer()

    def tap(kind, ts, p):
        if kind == "add":
            adds.append(AddRec(ts, p[0], p[2].value, p[3], p[4], p[1]))
        elif kind == "cancel":
            cancels.append(CancelRec(ts, p[0], p[1]))
        elif kind == "trade":
            trades.append(TradeRec(ts, p.price, p.qty, p.aggressor.value, p.maker_owner,
                                   p.taker_owner, p.maker_cid, p.taker_cid))
        elif kind == "step":
            m2, bb, ba = p
            stepr.append(StepRec(ts, m2, bb, ba))
        elif kind == "md":
            anon.extend(differ.on_event(p))

    Match(cfg, agents, seed, tap=tap).run()
    dt = cfg.dt_ns
    out_attr, out_anon = [], []
    for w0 in range(0, steps - window_steps + 1, window_steps):
        t0, t1 = w0 * dt, (w0 + window_steps) * dt
        st = [s for s in stepr if t0 <= s.ts < t1]
        a = [r for r in adds if t0 <= r.ts < t1]
        c = [r for r in cancels if t0 <= r.ts < t1]
        t = [r for r in trades if t0 <= r.ts < t1]
        for name in agents:
            fa = compute_features(name, [r for r in a if r.source == name],
                                  [r for r in c if r.source == name], t, st, dt)
            out_attr.append((name.split("#")[0], name, np.array([fa[k] for k in FEATURES])))
        an = [r for r in anon if t0 <= r.ts < t1]
        fm = compute_features(MARKET, [r for r in an if isinstance(r, AddRec)],
                              [r for r in an if isinstance(r, CancelRec)],
                              [r for r in an if isinstance(r, TradeRec)], st, dt)
        out_anon.append((",".join(sorted(k.split("#")[0] for k in agents)), MARKET,
                         np.array([fm[k] for k in FEATURES]), fm["period_ms"]))
    truth = {n: (k.split('#')[0], getattr(a, 'params', {})) for (n, a), k in zip(agents.items(), agents)}
    return out_attr, out_anon, truth
