"""Background order flow: noise, informed, momentum bursts, sweeps.

Each generator returns a list of (owner, action). The match loop executes them
at the venue with zero latency (they are the "market", not competitors).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from mm.core.book_view import BookView
from mm.core.types import CancelOrder, PlaceOrder, Side, TimeInForce
from mm.sim.exchange import INSTRUMENT
from mm.sim.process import Path

FAR = 10**6  # aggressive limit offset for marketable IOC orders


@dataclass(frozen=True, slots=True)
class FlowParams:
    noise_rate: float = 30.0       # arrivals per second
    noise_market_prob: float = 0.3
    noise_mean_qty: float = 3.0
    noise_offset_mean: float = 3.0  # ticks from reference for passive orders
    noise_ttl_steps: int = 300
    informed_prob: float = 0.03    # per step chance of checking signal
    informed_horizon: int = 50     # steps of lookahead
    informed_threshold: float = 4.0
    informed_qty: int = 5
    momentum_window: int = 30
    momentum_threshold: float = 15.0
    momentum_burst: int = 5
    momentum_cooldown: int = 300
    sweep_rate: float = 0.05       # per second
    sweep_qty: int = 60
    buy_bias: float = 0.5          # stress: one-sided flow (P(buy) for noise and sweeps)

    @staticmethod
    def sample(rng: np.random.Generator) -> "FlowParams":
        return FlowParams(
            noise_rate=float(rng.uniform(15, 50)),
            noise_market_prob=float(rng.uniform(0.15, 0.45)),
            noise_mean_qty=float(rng.uniform(2, 5)),
            noise_offset_mean=float(rng.uniform(2, 6)),
            informed_prob=float(rng.uniform(0.01, 0.06)),
            informed_threshold=float(rng.uniform(3, 8)),
            sweep_rate=float(rng.uniform(0.02, 0.1)),
            sweep_qty=int(rng.integers(30, 100)))


class FlowGenerator:
    def __init__(self, rng: np.random.Generator, params: FlowParams, path: Path,
                 dt_s: float, lot_size: int = 1, price_step: int = 1) -> None:
        self.rng, self.p, self.path, self.dt_s = rng, params, path, dt_s
        self.lot, self.step = lot_size, price_step
        self._n = 0
        self._ttl: deque[tuple[int, str]] = deque()
        self._mids: deque[float] = deque(maxlen=params.momentum_window + 1)
        self._burst_left, self._burst_side, self._cool = 0, Side.BUY, 0

    def _cid(self, tag: str) -> str:
        self._n += 1
        return f"{tag}{self._n}"

    def _px(self, x: float) -> int:
        return max(self.step, int(round(x / self.step)) * self.step)

    def _mkt(self, owner: str, side: Side, qty: int) -> tuple[str, PlaceOrder]:
        px = FAR if side is Side.BUY else self.step
        return owner, PlaceOrder(self._cid(owner[0]), INSTRUMENT, side, px, qty * self.lot,
                                 TimeInForce.IOC)

    def seed_book(self, f0: float, levels: int = 12, qty: int = 20) -> list:
        out = []
        for k in range(1, levels + 1):
            out.append(("noise", PlaceOrder(self._cid("n"), INSTRUMENT, Side.BUY,
                                            self._px(f0 - k), qty * self.lot)))
            out.append(("noise", PlaceOrder(self._cid("n"), INSTRUMENT, Side.SELL,
                                            self._px(f0 + k), qty * self.lot)))
        return out

    def step_actions(self, i: int, view: BookView) -> list:
        rng, p = self.rng, self.p
        out: list = []
        ref = self.path.fundamental[i] + self.path.noise[i]
        # expire noise limit orders
        while self._ttl and self._ttl[0][0] <= i:
            out.append(("noise", CancelOrder(self._ttl.popleft()[1])))
        # noise traders (Poisson arrivals)
        for _ in range(int(rng.poisson(p.noise_rate * self.dt_s))):
            side = Side.BUY if rng.random() < p.buy_bias else Side.SELL
            qty = 1 + int(rng.geometric(1.0 / p.noise_mean_qty)) - 1
            if rng.random() < p.noise_market_prob:
                out.append(self._mkt("noise", side, qty))
            else:
                off = rng.exponential(p.noise_offset_mean)
                px = self._px(ref - off if side is Side.BUY else ref + off)
                cid = self._cid("n")
                out.append(("noise", PlaceOrder(cid, INSTRUMENT, side, px, qty * self.lot)))
                self._ttl.append((i + p.noise_ttl_steps, cid))
        mid = view.mid()
        # informed: peeks at the future fundamental
        if mid is not None and rng.random() < p.informed_prob:
            j = min(i + p.informed_horizon, len(self.path.fundamental) - 1)
            sig = self.path.fundamental[j] - mid
            if abs(sig) > p.informed_threshold:
                out.append(self._mkt("informed", Side.BUY if sig > 0 else Side.SELL,
                                     p.informed_qty))
        # momentum bursts
        if mid is not None:
            self._mids.append(mid)
            if self._cool > 0:
                self._cool -= 1
            if (self._burst_left == 0 and self._cool == 0
                    and len(self._mids) > p.momentum_window):
                move = self._mids[-1] - self._mids[0]
                if abs(move) > p.momentum_threshold:
                    self._burst_left = p.momentum_burst
                    self._burst_side = Side.BUY if move > 0 else Side.SELL
                    self._cool = p.momentum_cooldown
            if self._burst_left > 0:
                out.append(self._mkt("momentum", self._burst_side, 2))
                self._burst_left -= 1
        # sweeps
        if rng.random() < p.sweep_rate * self.dt_s:
            out.append(self._mkt("sweep", Side.BUY if rng.random() < p.buy_bias else Side.SELL,
                                 p.sweep_qty))
        return out
