"""Baseline market maker. Exchange-agnostic: imports only mm.core and its own package."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from mm.core.book_view import BookView
from mm.core.interfaces import Strategy
from mm.core.types import (CancelAck, OrderAck, OrderReject, OwnFill, PlaceOrder, PublicTrade,
                           Side, Tick, TimeInForce)
from mm.strategy.baseline.adverse import OnlineRLS, build_features
from mm.strategy.baseline.fair_value import FairValueFilter
from mm.strategy.baseline.inventory import inventory_cost, urgency
from mm.strategy.baseline.quote_engine import INSTRUMENT, QuoteEngine

MS = 1_000_000


@dataclass(frozen=True, slots=True)
class BaselineParams:
    # edge model
    e_min: float = 0.5            # ticks of required edge after adverse selection and costs
    z_unc: float = 0.5            # weight on fair-value uncertainty
    as_pull: float = 6.0          # predicted adverse selection (ticks) above which a side is pulled
    horizons: tuple = (5, 20, 40)  # markout horizons (steps); the WORST predicted drives the edge
    lam: float = 0.998            # RLS forgetting
    w_flow: float = 0.25
    # inventory
    inv_frac: float = 0.7         # own soft limit as a fraction of the hard limit
    k_inv: float = 2.0            # ticks at |u| = 1 (before the (1+|u|) curvature)
    k_noise: float = 0.15         # relative noise on k_inv per step
    u0: float = 0.3               # start flattening here
    u_hard: float = 0.9
    u_cross: float = 0.95         # last resort: cross the spread
    max_cross_cost: float = 2.0   # ticks: only cross if the touch is this close to fair
    cross_gap: int = 20
    chunk: int = 3
    # quoting
    levels: int = 2
    gap: int = 1
    size_base: int = 3
    max_depth: int = 8
    hysteresis: int = 1
    min_gap: int = 3
    ack_timeout_ns: int = 100 * MS
    maker_fee: float = 0.0
    harden: bool = False          # Phase 7: randomize timing, offsets, sizes, skew curvature
    use_adverse: bool = True      # ablation switch: False = constant prior adverse selection

    @staticmethod
    def sample(rng: np.random.Generator) -> "BaselineParams":
        return BaselineParams(
            e_min=float(rng.uniform(0.4, 1.0)), z_unc=float(rng.uniform(0.3, 1.0)),
            horizons=tuple(max(2, int(round(h * float(rng.uniform(0.7, 1.4))))) for h in (5, 20, 40)),
            lam=float(rng.uniform(0.995, 0.9995)),
            w_flow=float(rng.uniform(0.1, 0.4)), inv_frac=float(rng.uniform(0.6, 0.85)),
            k_inv=float(rng.uniform(1.5, 3.5)), k_noise=float(rng.uniform(0.05, 0.25)),
            u0=float(rng.uniform(0.2, 0.4)), levels=int(rng.integers(1, 4)),
            gap=int(rng.integers(1, 3)), size_base=int(rng.integers(2, 6)),
            min_gap=int(rng.integers(2, 6)), chunk=int(rng.integers(2, 5)))


class BaselineMM(Strategy):
    LADDER = (1.0, 1.5, 2.0)

    def __init__(self, rng: np.random.Generator, limit: int, params: BaselineParams | None = None,
                 max_order_qty: int = 10**9) -> None:
        super().__init__(rng)
        self.p = params if params is not None else BaselineParams.sample(rng)
        self.limit = limit
        self.inv_limit = max(1, int(limit * self.p.inv_frac))
        self.max_order_qty = max_order_qty
        self.view = BookView()
        self.fair = FairValueFilter(w_flow=self.p.w_flow)
        self.model = {(sg, h): OnlineRLS(lam=self.p.lam) for sg in (1, -1) for h in self.p.horizons}
        self.q = QuoteEngine(self.p.levels, self.p.ack_timeout_ns)
        self.pos = 0
        self.step = 0
        self.now = 0
        self.last_mid: float | None = None
        self.v_fast = self.v_slow = 1.0
        # flow state
        self.f_signed = 0.0
        self.f_abs = 0.0
        self.last_trade_signed = 0.0
        self.avg_size = 2.0
        self.run = 0.0
        self.last_trade_step = 0
        self.pending: deque = deque()   # (due_step, side, mid0, feats, weight, horizon)
        self.qfeats: dict[str, np.ndarray] = {}
        self.last_cross = -10**9
        self.edge_mult = 1.0          # arm hooks (Phase 6); neutral = baseline behaviour
        self.fade_side = 0
        self.fade_extra = 0
        self.cash = 0
        self.diag = {"fills": 0, "crossed": 0}

    # ------------------------------------------------------------------ events
    def on_event(self, ev):
        if self.view.apply(ev):
            return []
        if isinstance(ev, Tick):
            return self._tick(ev.ts)
        if isinstance(ev, OrderAck):
            return self.q.on_ack(ev.client_order_id, ev.ts)
        if isinstance(ev, OwnFill):
            self._on_fill(ev)
        elif isinstance(ev, (CancelAck, OrderReject)):
            self.q.on_dead(ev.client_order_id)
            self.qfeats.pop(ev.client_order_id, None)
        elif isinstance(ev, PublicTrade):
            self._on_trade(ev)
        return []

    def _on_fill(self, ev: OwnFill) -> None:
        s = ev.side.value
        self.pos += s * ev.qty
        self.cash -= s * ev.price * ev.qty
        self.q.on_fill(ev.client_order_id, ev.qty)
        self.diag["fills"] += 1
        mid = self.view.mid()
        feats = self.qfeats.get(ev.client_order_id)
        if mid is not None and feats is not None:
            for h in self.p.horizons:
                self.pending.append((self.step + h, s, mid, feats, 2.0, h))

    def _flow(self) -> float:
        return self.f_signed / (self.f_abs + 1.0)

    def _features(self, sign: int, spread: float, vol_ratio: float) -> np.ndarray:
        imb = self.view.imbalance(3)
        lt = math.tanh(self.last_trade_signed / max(self.avg_size, 1.0))
        return build_features(sign, self._flow(), lt, imb, spread, vol_ratio,
                              self.step - self.last_trade_step, self.run)

    def _on_trade(self, ev: PublicTrade) -> None:
        mid, sp = self.view.mid(), self.view.spread()
        if mid is not None and sp is not None and ev.aggressor is not None:
            # virtual fill: an aggressive BUY would have lifted a resting ask (we'd have sold)
            s_virtual = -1 if ev.aggressor is Side.BUY else 1
            vr = math.sqrt(self.v_fast / max(self.v_slow, 1e-9))
            f = self._features(s_virtual, sp, vr)
            for h in self.p.horizons:
                self.pending.append((self.step + h, s_virtual, mid, f, 0.5, h))
        self.fair.update_trade(float(ev.price))
        a = ev.aggressor.value if ev.aggressor is not None else 0
        self.f_signed += a * ev.qty
        self.f_abs += ev.qty
        self.last_trade_signed = float(a * ev.qty)
        self.avg_size += 0.05 * (ev.qty - self.avg_size)
        self.run = (self.run + a) if (self.run * a > 0) else float(a)
        self.last_trade_step = self.step

    # -------------------------------------------------------------------- tick
    def _tick(self, ts: int) -> list:
        p = self.p
        self.step += 1
        self.now = ts
        acts: list = self.q.housekeeping(ts)
        self.f_signed *= 0.97
        self.f_abs *= 0.97
        mid, sp = self.view.mid(), self.view.spread()
        if mid is None or sp is None or sp <= 0:
            return acts
        if self.last_mid is not None:
            d = mid - self.last_mid
            self.v_fast = 0.9 * self.v_fast + 0.1 * d * d
            self.v_slow = 0.995 * self.v_slow + 0.005 * d * d
        self.last_mid = mid
        self.fair.predict(self.v_slow)
        micro = self.view.microprice()
        self.fair.update_book(micro if micro is not None else mid, float(sp))
        vol_ratio = math.sqrt(self.v_fast / max(self.v_slow, 1e-9))
        self._resolve_pending(mid)
        fv = self.fair.value(self._flow(), float(sp))
        bb, ba = self.view.best_bid(), self.view.best_ask()
        u = max(-1.0, min(1.0, self.pos / self.inv_limit))
        z = urgency(u, p.u0, p.u_hard)
        k_eff = p.k_inv * min(1.5, max(0.5, 1.0 + p.k_noise * float(self.rng.standard_normal())))
        min_gap = p.min_gap + int(self.rng.integers(0, 3))
        self._curv = 1.0
        if p.harden:                                         # tells: cadence, skew slope/shape
            k_eff = p.k_inv * min(1.6, max(0.4, 1.0 + 0.3 * float(self.rng.standard_normal())))
            self._curv = max(0.2, 1.0 + 0.5 * float(self.rng.standard_normal()))
            min_gap += int(self.rng.integers(0, 6))

        feats_by_sign: dict[int, np.ndarray] = {}
        for sign in (1, -1):
            feats_by_sign[sign] = self._features(sign, float(sp), vol_ratio)
            if p.harden and self.rng.random() < 0.15:        # randomized refresh timing: skip a beat
                continue
            desired = self._desired(sign, fv, feats_by_sign[sign], u, z, k_eff, bb, ba)
            acts += self.q.reconcile(sign, desired, ts, self.step, p.hysteresis, min_gap)
            for slot in self.q.live[sign]:
                if slot is not None and slot.cid not in self.qfeats:
                    self.qfeats[slot.cid] = feats_by_sign[sign]
        if len(self.qfeats) > 4000:
            keep = set(self.q.by_cid) | set(self.q.retiring)
            self.qfeats = {c: f for c, f in self.qfeats.items() if c in keep}
        acts += self._maybe_cross(fv, bb, ba, u)
        return acts

    def _resolve_pending(self, mid: float) -> None:
        # horizons differ, so due times are not monotone in the queue: scan it
        if not self.pending:
            return
        keep: deque = deque()
        for e in self.pending:
            if e[0] <= self.step:
                _, s, m0, feats, w, h = e
                self.model[(s, h)].update(feats, s * (mid - m0), w)
            else:
                keep.append(e)
        self.pending = keep

    def _desired(self, sign, fv, feats, u, z, k_eff, bb, ba) -> list:
        p = self.p
        pred = min(self.model[(sign, h)].predict(feats) for h in p.horizons)   # worst horizon
        if not p.use_adverse:
            pred = -0.3
        as_eff = max(0.0, -pred) + p.z_unc * self.fair.sigma
        if as_eff > p.as_pull:
            return []                                    # toxic: no quote on this side
        adds = sign * u > 0
        ic = sign * inventory_cost(u, k_eff, getattr(self, '_curv', 1.0))
        edge = p.e_min * self.edge_mult + p.maker_fee + as_eff + ic
        reducing = sign * u < 0
        edge = max(edge, 0.5 * p.e_min * self.edge_mult) if not (reducing and z > 0) else max(edge, 0.0)
        target = fv - sign * edge
        if sign > 0:
            p0 = min(math.floor(target), bb + 1)
            if reducing and z > 0:
                cap = min(bb + 1, math.floor(fv))
                if cap > p0:
                    p0 += int(round(z * (cap - p0)))
            p0 = min(p0, ba - 1)
            if p0 < bb - p.max_depth or p0 <= 0:
                return []
        else:
            p0 = max(math.ceil(target), ba - 1)
            if reducing and z > 0:
                cap = max(ba - 1, math.ceil(fv))
                if cap < p0:
                    p0 -= int(round(z * (p0 - cap)))
            p0 = max(p0, bb + 1)
            if p0 > ba + p.max_depth:
                return []
        if self.fade_side == sign:                       # forced-flatten fade: lean in, one tick
            p0 = min(p0 + 1, ba - 1) if sign > 0 else max(p0 - 1, bb + 1)
        if p.harden and self.rng.random() < 0.3:             # jittered offset, always the SAFE direction
            p0 = p0 - 1 if sign > 0 else p0 + 1               # (a real, fillable decoy: never more aggressive)
        room = self.inv_limit - sign * self.pos if adds or u == 0 else self.inv_limit + abs(self.pos)
        room = max(0, room)
        out: list = []
        scale = (1.0 - z) if adds else 1.0
        for i in range(p.levels):
            qty = int(round(p.size_base * self.LADDER[i] * scale))
            if p.harden:
                qty = max(1, qty + int(self.rng.integers(-1, 2)))   # size randomization
            if i == 0 and self.fade_side == sign:
                qty += self.fade_extra
            qty = min(qty, self.max_order_qty, room)
            if qty < 1:
                out.append(None)
                continue
            room -= qty
            out.append((p0 - sign * i * p.gap, qty))
        return out

    def _maybe_cross(self, fv, bb, ba, u) -> list:
        p = self.p
        if abs(u) < p.u_cross or self.step - self.last_cross < p.cross_gap or self.pos == 0:
            return []
        qty = min(p.chunk, abs(self.pos), self.max_order_qty)
        if self.pos > 0 and fv - bb <= p.max_cross_cost:
            side, px = Side.SELL, bb
        elif self.pos < 0 and ba - fv <= p.max_cross_cost:
            side, px = Side.BUY, ba
        else:
            return []                                    # price-aware: wait rather than dump
        self.last_cross = self.step
        self.diag["crossed"] += 1
        self.q.msgs += 1
        return [PlaceOrder(self.q._cid(), INSTRUMENT, side, px, qty, TimeInForce.IOC)]
