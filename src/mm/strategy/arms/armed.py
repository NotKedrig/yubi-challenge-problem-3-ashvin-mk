"""BaselineMM + exploit arms + controller. mode: 'base' | 'fade' | 'vol_lag' | 'both' | 'controller'."""
from __future__ import annotations

import numpy as np

from mm.core.types import PublicTrade, Tick
from mm.strategy.arms.arms import Arm, ForcedFlattenFade, VolLag
from mm.strategy.arms.controller import ArmController
from mm.strategy.baseline.mm_baseline import BaselineMM


class ArmedMM(BaselineMM):
    WINDOW = 150     # steps per controller decision

    def __init__(self, rng, limit, params=None, max_order_qty=10**9, mode: str = "controller") -> None:
        super().__init__(rng, limit, params, max_order_qty)
        self.mode = mode
        self.fade, self.vol = ForcedFlattenFade(), VolLag()
        self.arms: dict[str, Arm] = {"fade": self.fade, "vol_lag": self.vol}
        self.ctl = ArmController(["fade", "vol_lag"], np.random.default_rng(rng.integers(2**32))) \
            if mode == "controller" else None
        self.cur = "base"
        self._eq0 = 0.0
        self._ctx0 = 0
        self.arm_windows = {"base": 0, "fade": 0, "vol_lag": 0}

    def _equity(self) -> float:
        m = self.view.mid()
        return self.cash + self.pos * (m if m is not None else 0.0)

    def on_event(self, ev):
        if isinstance(ev, PublicTrade) and ev.aggressor is not None:
            self.fade.on_trade(ev.ts, ev.aggressor.value, ev.qty, self.step)
        return super().on_event(ev)

    def _tick(self, ts: int) -> list:
        for a in self.arms.values():
            a.update(self)
        self._select()
        return super()._tick(ts)

    def _select(self) -> None:
        if self.mode == "base":
            self.cur = "base"
        elif self.mode in ("fade", "vol_lag"):
            self.cur = self.mode
        elif self.mode == "both":
            self.cur = "both"
        elif self.step % self.WINDOW == 0 and self.view.mid() is not None:
            eq = self._equity()
            if self.step > 0:
                self.ctl.update(self._ctx0, self.cur, eq - self._eq0)
            self._ctx0 = int((self.v_fast / max(self.v_slow, 1e-9)) ** 0.5 > 1.3)
            self.cur = self.ctl.choose(self._ctx0)
            self._eq0 = eq
            self.arm_windows[self.cur] += 1
        # apply overlays: an arm only acts while its trigger is on
        self.edge_mult, self.fade_side, self.fade_extra = 1.0, 0, 0
        if self.cur in ("fade", "both") and self.fade.active():
            self.fade.apply(self)
        if self.cur in ("vol_lag", "both") and self.vol.active():
            e, fs, fe = self.fade_side, self.fade_side, self.fade_extra
            self.vol.apply(self)
            self.fade_side, self.fade_extra = fs, fe
