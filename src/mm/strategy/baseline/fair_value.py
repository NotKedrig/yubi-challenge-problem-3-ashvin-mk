"""Fair value: scalar Kalman filter over microprice and trade-price observations,
plus a bounded trade-sign flow tilt. Exposes an uncertainty estimate."""
from __future__ import annotations

import math


class FairValueFilter:
    def __init__(self, r_micro: float = 0.6, r_trade: float = 2.0, w_flow: float = 0.25,
                 q_floor: float = 0.01) -> None:
        self.r_micro, self.r_trade, self.w_flow, self.q_floor = r_micro, r_trade, w_flow, q_floor
        self.x: float | None = None
        self.P = 1.0

    def predict(self, var_per_step: float) -> None:
        self.P += max(var_per_step, self.q_floor)

    def update(self, z: float, r: float) -> None:
        if self.x is None:
            self.x, self.P = z, r
            return
        k = self.P / (self.P + r)
        self.x += k * (z - self.x)
        self.P *= 1 - k

    def update_book(self, micro: float, spread: float) -> None:
        # a wide spread makes the microprice a noisier observation
        self.update(micro, self.r_micro * (1.0 + spread * spread / 4.0))

    def update_trade(self, price: float) -> None:
        self.update(price, self.r_trade)

    def value(self, flow: float, spread: float) -> float | None:
        """Filtered price tilted by flow in [-1,1], at most w_flow * half-spread."""
        if self.x is None:
            return None
        return self.x + self.w_flow * max(-1.0, min(1.0, flow)) * max(spread, 1.0) / 2.0

    @property
    def sigma(self) -> float:
        return math.sqrt(self.P)
