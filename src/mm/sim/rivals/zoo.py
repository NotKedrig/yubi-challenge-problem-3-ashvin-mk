"""The rival zoo. Every parameter is sampled per match from the agent's own rng."""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from mm.core.types import PublicTrade, Side, TimeInForce
from mm.sim.rivals.base import Rival


class Quoter(Rival):
    """Generic two-sided quoter; subclasses override small hooks."""
    kind = "quoter"

    @classmethod
    def sample_params(cls, rng):
        return dict(k_skew=float(rng.uniform(1, 4)), c_vol=float(rng.uniform(1, 2.5)),
                    h_min=float(rng.uniform(1, 2.5)), size=int(rng.integers(3, 9)),
                    limit=int(rng.integers(30, 61)), refresh=int(rng.integers(5, 21)),
                    soft=0.7, hard=0.9, chunk=int(rng.integers(3, 8)))

    def __init__(self, rng, params=None):
        super().__init__(rng, params)
        self.sigma = 1.0          # EWMA of |dmid| per step (ticks)
        self._last_mid: float | None = None
        self._quoted_fv: float | None = None

    # ---- hooks ----
    def fair(self) -> float:
        return self.view.mid()

    def half(self) -> float:
        p = self.params
        return max(p["h_min"], p["c_vol"] * self.sigma * math.sqrt(p["refresh"]))

    def skew(self) -> float:
        return self.params["k_skew"] * self.pos / self.params["limit"]

    def due(self, fv: float) -> bool:
        return (self.step % self.params["refresh"] == 0
                or (self._quoted_fv is not None and abs(fv - self._quoted_fv) >= 1.5))

    def adjust(self, bid: int, ask: int):
        return bid, ask

    def pulled(self) -> bool:
        return False

    # ---- core ----
    def decide(self):
        mid = self.view.mid()
        if mid is None:
            return []
        if self._last_mid is not None:
            self.sigma = 0.94 * self.sigma + 0.06 * abs(mid - self._last_mid)
        self._last_mid = mid
        p = self.params
        u = self.pos / p["limit"]
        acts: list = []
        if abs(u) >= p["hard"]:
            acts += self.flatten_ioc(p["chunk"])
        if self.pulled():
            return acts + self.cancel_all()
        fv = self.fair()
        if not self.due(fv) and not acts:
            return []
        r = fv - self.skew()
        h = self.half()
        bid, ask = max(1, math.floor(r - h)), math.ceil(r + h)
        bid, ask = self.adjust(bid, ask)
        if ask <= bid:
            ask = bid + 1
        self._quoted_fv = fv
        s = p["size"]
        bq = 0 if u > p["soft"] else max(1, int(round(s * (1 - max(0.0, u)))))
        aq = 0 if u < -p["soft"] else max(1, int(round(s * (1 - max(0.0, -u)))))
        return acts + self.requote(bid, ask, bq, aq)


class AvellanedaStoikov(Quoter):
    kind = "as_skew"


class ImbalanceMaker(Quoter):
    kind = "imbalance_mm"

    @classmethod
    def sample_params(cls, rng):
        d = super().sample_params(rng)
        d["imb_w"] = float(rng.uniform(0.15, 0.5))
        d["refresh"] = int(rng.integers(3, 12))
        return d

    def fair(self) -> float:
        mp = self.view.microprice()
        sp = self.view.spread() or 1
        return mp + self.params["imb_w"] * self.view.imbalance(3) * sp


class VPINMaker(Quoter):
    kind = "vpin_mm"

    @classmethod
    def sample_params(cls, rng):
        d = super().sample_params(rng)
        d.update(bucket=int(rng.integers(15, 40)), nb=int(rng.integers(20, 50)),
                 widen_at=float(rng.uniform(0.45, 0.7)), pull_at=float(rng.uniform(0.8, 0.95)),
                 pull_steps=int(rng.integers(50, 200)))
        return d

    def __init__(self, rng, params=None):
        super().__init__(rng, params)
        self._b = self._s = 0
        self._imb: deque[float] = deque(maxlen=self.params["nb"])
        self._pull_until = -1
        self.vpin = 0.0

    def on_trade(self, ev: PublicTrade) -> None:
        if ev.aggressor is Side.BUY:
            self._b += ev.qty
        elif ev.aggressor is Side.SELL:
            self._s += ev.qty
        V = self.params["bucket"]
        while self._b + self._s >= V:
            tot = self._b + self._s
            frac = V / tot
            self._imb.append(abs(self._b - self._s) * frac / V)
            self._b = int(self._b * (1 - frac)); self._s = int(self._s * (1 - frac))
        if len(self._imb) == self._imb.maxlen:
            self.vpin = sum(self._imb) / len(self._imb)
            if self.vpin > self.params["pull_at"]:
                self._pull_until = self.step + self.params["pull_steps"]

    def pulled(self) -> bool:
        return self.step < self._pull_until

    def half(self) -> float:
        h = super().half()
        w = self.params["widen_at"]
        return h * (1 + 2 * (self.vpin - w)) if self.vpin > w else h


class PennyJumper(Quoter):
    kind = "penny_jumper"

    @classmethod
    def sample_params(cls, rng):
        d = super().sample_params(rng)
        d["refresh"] = int(rng.integers(8, 25))   # fixed cadence
        d["h_floor"] = float(rng.uniform(1.0, 3.0))
        return d

    def due(self, fv):
        return self.step % self.params["refresh"] == 0     # strictly periodic

    def half(self):
        return self.params["h_floor"]

    def adjust(self, bid, ask):
        bb, ba = self.view.best_bid(), self.view.best_ask()
        own_b = {v[1] for v in self.open.values() if v[0] is Side.BUY}
        if bb is not None and bb + 1 <= bid and bb not in own_b:
            bid = bb + 1
        own_a = {v[1] for v in self.open.values() if v[0] is Side.SELL}
        if ba is not None and ba - 1 >= ask and ba not in own_a:
            ask = ba - 1
        return bid, ask


class HardLimitFlattener(Quoter):
    kind = "flattener"

    @classmethod
    def sample_params(cls, rng):
        d = super().sample_params(rng)
        d.update(k_skew=0.0, hard=float(rng.uniform(0.6, 0.85)), soft=float(rng.uniform(0.4, 0.6)),
                 fixed_half=float(rng.uniform(1.5, 4)), chunk=int(rng.integers(2, 6)))
        return d

    def half(self):
        return self.params["fixed_half"]


class RandomQuoter(Rival):
    kind = "random_quoter"

    @classmethod
    def sample_params(cls, rng):
        return dict(refresh=int(rng.integers(5, 40)), mean_off=float(rng.uniform(1, 6)),
                    max_size=int(rng.integers(2, 10)), limit=int(rng.integers(20, 50)))

    def decide(self):
        mid = self.view.mid()
        p = self.params
        if mid is None or self.step % p["refresh"]:
            return []
        r = self.rng
        bid = max(1, math.floor(mid - 0.5 - r.exponential(p["mean_off"])))
        ask = math.ceil(mid + 0.5 + r.exponential(p["mean_off"]))
        bq = int(r.integers(1, p["max_size"] + 1)) if self.pos < p["limit"] else 0
        aq = int(r.integers(1, p["max_size"] + 1)) if self.pos > -p["limit"] else 0
        return self.requote(bid, ask, bq, aq)


class TrendFollower(Rival):
    kind = "trend"

    @classmethod
    def sample_params(cls, rng):
        return dict(fast=float(rng.uniform(0.05, 0.2)), slow=float(rng.uniform(0.005, 0.03)),
                    thr=float(rng.uniform(0.4, 2.0)), qty=int(rng.integers(2, 6)),
                    limit=int(rng.integers(10, 30)), cooldown=int(rng.integers(10, 50)))

    def __init__(self, rng, params=None):
        super().__init__(rng, params)
        self._f = self._s = None
        self._cool = 0

    def decide(self):
        mid = self.view.mid()
        p = self.params
        if mid is None:
            return []
        if self._f is None:
            self._f = self._s = mid
        self._f += p["fast"] * (mid - self._f)
        self._s += p["slow"] * (mid - self._s)
        if self._cool > 0:
            self._cool -= 1
            return []
        sig = self._f - self._s
        if sig > p["thr"] and self.pos < p["limit"]:
            self._cool = p["cooldown"]
            a = self.view.best_ask()
            return [self.place(Side.BUY, (a or 10**6) + 30, p["qty"], TimeInForce.IOC)]
        if sig < -p["thr"] and self.pos > -p["limit"]:
            self._cool = p["cooldown"]
            b = self.view.best_bid()
            return [self.place(Side.SELL, max(1, (b or 1) - 30), p["qty"], TimeInForce.IOC)]
        return []


class AdaptiveLearner(Rival):
    """Epsilon-greedy over half-spread arms; reward = 5-step markout per fill."""
    kind = "adaptive"
    ARMS = (1, 2, 3, 4, 6)

    @classmethod
    def sample_params(cls, rng):
        return dict(eps=float(rng.uniform(0.05, 0.2)), refresh=int(rng.integers(8, 25)),
                    size=int(rng.integers(2, 7)), limit=int(rng.integers(20, 50)),
                    horizon=5, k_skew=float(rng.uniform(1, 3)))

    def __init__(self, rng, params=None):
        super().__init__(rng, params)
        self.q = [0.0] * len(self.ARMS)
        self.n = [0] * len(self.ARMS)
        self.arm = 1
        self._pending: deque[tuple[int, int, int, int]] = deque()  # (due_step, arm, side, price)

    def on_fill(self, ev):
        self._pending.append((self.step + self.params["horizon"], self.arm, ev.side.value, ev.price))

    def decide(self):
        mid = self.view.mid()
        p = self.params
        if mid is None:
            return []
        while self._pending and self._pending[0][0] <= self.step:
            _, arm, side, price = self._pending.popleft()
            reward = side * (mid - price)
            self.n[arm] += 1
            self.q[arm] += (reward - self.q[arm]) / self.n[arm]
        if self.step % p["refresh"]:
            return []
        if self.rng.random() < p["eps"]:
            self.arm = int(self.rng.integers(len(self.ARMS)))
        else:
            self.arm = int(np.argmax(self.q))
        h = self.ARMS[self.arm]
        r = mid - p["k_skew"] * self.pos / p["limit"]
        bq = p["size"] if self.pos < p["limit"] else 0
        aq = p["size"] if self.pos > -p["limit"] else 0
        return self.requote(math.floor(r - h), math.ceil(r + h), bq, aq)


KINDS: dict[str, type[Rival]] = {c.kind: c for c in (
    AvellanedaStoikov, ImbalanceMaker, VPINMaker, PennyJumper, HardLimitFlattener,
    RandomQuoter, TrendFollower, AdaptiveLearner)}


def make_rival(kind: str, rng: np.random.Generator) -> Rival:
    return KINDS[kind](rng)
