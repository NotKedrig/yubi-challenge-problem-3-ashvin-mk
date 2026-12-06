"""Rival types that are NOT in the training zoo. Used only to test that the opponent
model says "unknown" instead of confidently mislabelling."""
from __future__ import annotations

import math

from mm.core.types import Side, TimeInForce
from mm.sim.rivals.base import Rival


class StaticLadder(Rival):
    """Wide multi-level ladder, refreshed very rarely, big sizes (iceberg-ish)."""
    kind = "static_ladder"

    @classmethod
    def sample_params(cls, rng):
        return dict(levels=int(rng.integers(4, 8)), start=int(rng.integers(3, 8)), gap=int(rng.integers(1, 4)),
                    size=int(rng.integers(8, 20)), refresh=int(rng.integers(300, 900)))

    def decide(self):
        mid = self.view.mid()
        p = self.params
        if mid is None or self.step % p["refresh"]:
            return []
        acts = self.cancel_all()
        for i in range(p["levels"]):
            off = p["start"] + i * p["gap"]
            acts.append(self.place(Side.BUY, max(1, math.floor(mid - off)), p["size"]))
            acts.append(self.place(Side.SELL, math.ceil(mid + off), p["size"]))
        return acts


class MomentumQuoter(Rival):
    """Skews quotes with recent PRICE momentum (not inventory), refreshes on every move."""
    kind = "momentum_quoter"

    @classmethod
    def sample_params(cls, rng):
        return dict(half=float(rng.uniform(1.5, 4)), beta=float(rng.uniform(0.5, 2.0)),
                    size=int(rng.integers(2, 6)), win=int(rng.integers(10, 40)))

    def __init__(self, rng, params=None):
        super().__init__(rng, params)
        self._hist = []
        self._last = None

    def decide(self):
        mid = self.view.mid()
        if mid is None:
            return []
        p = self.params
        self._hist.append(mid)
        self._hist = self._hist[-p["win"]:]
        mom = mid - self._hist[0]
        r = mid + p["beta"] * math.tanh(mom / 5.0)
        key = (math.floor(r - p["half"]), math.ceil(r + p["half"]))
        if key == self._last:
            return []
        self._last = key
        return self.requote(max(1, key[0]), key[1], p["size"], p["size"])


class Sniper(Rival):
    """Tiny passive quotes plus liquidity-taking when book imbalance is extreme."""
    kind = "sniper"

    @classmethod
    def sample_params(cls, rng):
        return dict(thr=float(rng.uniform(0.6, 0.85)), qty=int(rng.integers(2, 6)),
                    cooldown=int(rng.integers(5, 30)), limit=int(rng.integers(10, 30)))

    def __init__(self, rng, params=None):
        super().__init__(rng, params)
        self._cool = 0

    def decide(self):
        if self._cool > 0:
            self._cool -= 1
            return []
        imb, p = self.view.imbalance(2), self.params
        bb, ba = self.view.best_bid(), self.view.best_ask()
        if bb is None or ba is None:
            return []
        if imb > p["thr"] and self.pos < p["limit"]:
            self._cool = p["cooldown"]
            return [self.place(Side.BUY, ba + 5, p["qty"], TimeInForce.IOC)]
        if imb < -p["thr"] and self.pos > -p["limit"]:
            self._cool = p["cooldown"]
            return [self.place(Side.SELL, max(1, bb - 5), p["qty"], TimeInForce.IOC)]
        return []


UNSEEN = {c.kind: c for c in (StaticLadder, MomentumQuoter, Sniper)}
