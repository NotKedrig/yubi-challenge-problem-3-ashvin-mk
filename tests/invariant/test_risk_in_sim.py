"""GuardedStrategy inside the full simulator: every rival archetype, tight limits.
Truth position comes from the venue's fill log, not from the gate."""
import numpy as np
import pytest

from mm.risk.config import RiskConfig
from mm.risk.gate import RiskGate
from mm.risk.guarded import GuardedStrategy
from mm.sim.match import Match, MatchConfig
from mm.sim.rivals.zoo import KINDS, make_rival

LIMIT = 8


@pytest.mark.parametrize("kind", sorted(KINDS))
@pytest.mark.parametrize("seed", [1, 2])
def test_position_limit_holds_in_simulator(kind, seed):
    ss = np.random.SeedSequence(seed + 500)
    rngs = [np.random.default_rng(s) for s in ss.spawn(len(KINDS) + 2)]
    cfg = MatchConfig.sample(rngs[-1], n_steps=1500)
    agents = {k: make_rival(k, r) for k, r in zip(KINDS, rngs)}
    gate = RiskGate(RiskConfig(position_limit=LIMIT, max_order_qty=6, max_notional=10**6,
                               price_band_ticks=30, max_msgs_per_sec=200, cancel_reserve=20,
                               cancel_grace_ns=0))
    agents["guarded"] = GuardedStrategy(make_rival(kind, rngs[-2]), gate)
    res = Match(cfg, agents, seed).run()
    rec = res.agents["guarded"]
    assert int(np.abs(rec.pos_series).max()) <= LIMIT
    assert gate.pos.get("X", 0) == rec.pos            # gate accounting == venue truth
    assert gate.cash == rec.cash
    assert not gate.sw["exception"].tripped           # no internal exceptions
