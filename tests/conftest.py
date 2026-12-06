import numpy as np
import pytest

from mm.sim.match import Match, MatchConfig
from mm.sim.rivals.zoo import KINDS, make_rival


def build(seed: int, n_steps: int = 1500):
    ss = np.random.SeedSequence(seed + 1000)
    rngs = [np.random.default_rng(s) for s in ss.spawn(len(KINDS) + 1)]
    cfg = MatchConfig.sample(rngs[-1], n_steps=n_steps)
    agents = {k: make_rival(k, r) for k, r in zip(KINDS, rngs)}
    return Match(cfg, agents, seed)


@pytest.fixture(scope="session")
def small_match():
    return build(7).run()
