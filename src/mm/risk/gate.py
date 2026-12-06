"""Risk gate: every outgoing action passes through RiskGate.filter().

State is rebuilt only from events (observe) and approved actions (filter):
  * worst-case exposure counts every order that could still fill: pending,
    live, cancel-requested (until CancelAck) and, for cancel_grace_ns after
    the CancelAck, a "closing" tombstone (late fills from reordered delivery);
  * position comes from OwnFill events, de-duplicated by fill_id.
Everything is fail-closed: unknown fair value, malformed fields, unknown
action types are rejected, never raised.
"""
from __future__ import annotations

import logging
from collections import Counter, deque
from dataclasses import dataclass

from mm.core.book_view import BookView
from mm.core.types import (BookDelta, BookSnapshot, CancelAck, CancelOrder, OrderAck,
                           OrderReject, OwnFill, PlaceOrder, PublicTrade, ReplaceOrder, Side,
                           Tick)
from mm.risk.config import SEC, RiskConfig
from mm.risk.killswitch import KillSwitch

log = logging.getLogger("mm.risk")


@dataclass(slots=True)
class _Open:
    cid: str
    instrument: str
    side: Side
    price: int
    remaining: int
    acked: bool = False
    cancel_ts: int | None = None   # last time a cancel was requested
    close_ts: int | None = None    # CancelAck seen; tombstone until close_ts + grace
    rejects: int = 0


class RiskGate:
    SWITCHES = ("drawdown", "stale", "rejects", "fill_rate", "reconcile", "exception")

    def __init__(self, cfg: RiskConfig) -> None:
        self.cfg = cfg
        self.sw = {
            "drawdown": KillSwitch("drawdown", cfg.cooldown_ns, cfg.drawdown_max_trips),
            "stale": KillSwitch("stale", cfg.cooldown_ns, None),
            "rejects": KillSwitch("rejects", cfg.cooldown_ns, None),
            "fill_rate": KillSwitch("fill_rate", cfg.cooldown_ns, None),
            "reconcile": KillSwitch("reconcile", cfg.cooldown_ns, None),
            "exception": KillSwitch("exception", cfg.cooldown_ns, 1),  # latched
        }
        self.views: dict[str, BookView] = {}
        self.pos: dict[str, int] = {}
        self.cash = 0
        self.marks: dict[str, float] = {}
        self.open: dict[str, _Open] = {}
        self._seen_cids: set[str] = set()
        self._fill_ids: set[str] = set()
        self._msgs: deque[int] = deque()
        self._rejects: deque[int] = deque()
        self._fills: deque[int] = deque()
        self.now = 0
        self.last_md_ts: int | None = None
        self.peak = 0.0
        self.counters: Counter[str] = Counter()
        self.rejections: deque[tuple[int, str, str]] = deque(maxlen=10_000)  # (ts, kind, reason)
        self.audit: deque[tuple[int, str, str]] = deque(maxlen=10_000)       # (ts, event, detail)

    # ------------------------------------------------------------------ mode
    @property
    def safe(self) -> bool:
        return any(s.tripped for s in self.sw.values())

    def active_reasons(self) -> list[str]:
        return [f"{s.name}:{s.reason}" for s in self.sw.values() if s.tripped]

    def _note(self, event: str, detail: str) -> None:
        self.audit.append((self.now, event, detail))
        log.warning("risk[%d] %s %s", self.now, event, detail)

    def _trip(self, name: str, reason: str) -> None:
        if self.sw[name].trip(self.now, reason):
            self._note("TRIP", f"{name}: {reason}")

    def enter_safe(self, reason: str, ts: int | None = None) -> None:
        if ts is not None:
            self.now = max(self.now, ts)
        self._trip("exception", reason)

    def reset(self, ts: int | None = None) -> None:
        """Manual operator reset: clears all switches, including latches."""
        if ts is not None:
            self.now = max(self.now, ts)
        for s in self.sw.values():
            s.reset()
        self.peak = self.pnl()
        self._note("RESET", "manual")

    # --------------------------------------------------------------- queries
    def fair(self, inst: str) -> float | None:
        v = self.views.get(inst)
        if v is None:
            return None
        m = v.mid()
        if m is not None:
            return m
        b, a = v.best_bid(), v.best_ask()
        return float(b if b is not None else a) if (b is not None or a is not None) else None

    def exposure(self, inst: str) -> tuple[int, int]:
        """(resting buy qty, resting sell qty) that could still fill."""
        b = s = 0
        for o in self.open.values():
            if o.instrument == inst:
                if o.side is Side.BUY:
                    b += o.remaining
                else:
                    s += o.remaining
        return b, s

    def pnl(self) -> float:
        tot = float(self.cash)
        for inst, p in self.pos.items():
            if p:
                tot += p * self.marks.get(inst, 0.0)
        return tot

    # ----------------------------------------------------------------- events
    def observe(self, ev: object) -> None:
        ts = getattr(ev, "ts", None)
        if type(ts) is int:
            self.now = max(self.now, ts)
        if isinstance(ev, (BookSnapshot, BookDelta)):
            v = self.views.setdefault(ev.instrument, BookView())
            v.apply(ev)
            self.last_md_ts = self.now
            m = v.mid()
            if m is not None:
                self.marks[ev.instrument] = m
                self._check_drawdown()
        elif isinstance(ev, PublicTrade):
            self.last_md_ts = self.now
        elif isinstance(ev, OwnFill):
            self._on_fill(ev)
        elif isinstance(ev, OrderAck):
            o = self.open.get(ev.client_order_id)
            if o:
                o.acked = True
        elif isinstance(ev, CancelAck):
            o = self.open.get(ev.client_order_id)
            if o:
                self._close(o)
        elif isinstance(ev, OrderReject):
            self._on_reject(ev)
        elif isinstance(ev, Tick):
            pass
        self._service()

    def _close(self, o: _Open) -> None:
        """Order is dead per the venue; keep its exposure as a tombstone for the grace
        period so fills delivered late (reordering) are still covered."""
        if self.cfg.cancel_grace_ns > 0:
            if o.close_ts is None:
                o.close_ts = self.now
        else:
            self.open.pop(o.cid, None)

    def _on_fill(self, ev: OwnFill) -> None:
        if ev.fill_id in self._fill_ids:
            self.counters["dup_fill_ignored"] += 1
            return
        self._fill_ids.add(ev.fill_id)
        s = ev.side.value
        self.pos[ev.instrument] = self.pos.get(ev.instrument, 0) + s * ev.qty
        self.cash += -s * ev.price * ev.qty - ev.fee
        self.marks.setdefault(ev.instrument, float(ev.price))
        o = self.open.get(ev.client_order_id)
        if o is None:
            self.counters["fill_for_unknown_order"] += 1
        else:
            o.remaining -= ev.qty
            if o.remaining <= 0:
                del self.open[ev.client_order_id]
        self._fills.append(self.now)
        self._prune_all()
        if len(self._fills) >= self.cfg.fill_max:
            self._trip("fill_rate", f"{len(self._fills)} fills in window")
        self._check_drawdown()

    def _on_reject(self, ev: OrderReject) -> None:
        self._rejects.append(self.now)
        self._prune_all()
        if len(self._rejects) >= self.cfg.reject_max:
            self._trip("rejects", f"{len(self._rejects)} rejects in window")
        o = self.open.get(ev.client_order_id)
        if o is None:
            return
        if o.cancel_ts is None:
            del self.open[ev.client_order_id]    # placement refused: never rested
        else:
            # Ambiguous: could be the placement or the cancel being refused. Keep the
            # exposure until a CancelAck, a full fill, or a second reject.
            o.rejects += 1
            if o.rejects >= 2:
                self._close(o)

    def reconcile_position(self, inst: str, venue_pos: int) -> None:
        """Adopt the venue's position (e.g. from a snapshot). A mismatch means a lost fill."""
        mine = self.pos.get(inst, 0)
        if mine != venue_pos:
            self._note("RECONCILE", f"{inst}: gate={mine} venue={venue_pos}")
            self.pos[inst] = venue_pos
            self._trip("reconcile", f"position mismatch {mine} vs {venue_pos}")

    # ------------------------------------------------------------- switches
    def _prune_all(self) -> None:
        for dq, w in ((self._rejects, self.cfg.reject_window_ns),
                      (self._fills, self.cfg.fill_window_ns), (self._msgs, SEC)):
            while dq and dq[0] <= self.now - w:
                dq.popleft()

    def _check_drawdown(self) -> None:
        p = self.pnl()
        if p > self.peak:
            self.peak = p
        if self.peak - p > self.cfg.max_drawdown:
            self._trip("drawdown", f"drawdown {self.peak - p:.1f} > {self.cfg.max_drawdown}")

    def _service(self) -> None:
        """Time-driven checks, tombstone expiry, and re-arming."""
        self._prune_all()
        if self.last_md_ts is not None and self.now - self.last_md_ts > self.cfg.stale_ns:
            self._trip("stale", f"no market data for {(self.now - self.last_md_ts) / SEC:.2f}s")
        g = self.cfg.cancel_grace_ns
        if g > 0:
            for cid in [c for c, o in self.open.items()
                        if o.close_ts is not None and self.now >= o.close_ts + g]:
                del self.open[cid]
        healthy = {
            "drawdown": True,
            "stale": self.last_md_ts is not None and self.now - self.last_md_ts <= self.cfg.stale_ns,
            "rejects": len(self._rejects) < self.cfg.reject_max,
            "fill_rate": len(self._fills) < self.cfg.fill_max,
            "reconcile": True,
            "exception": False,
        }
        for name, s in self.sw.items():
            if s.can_rearm(self.now, healthy[name]):
                s.rearm()
                if name == "drawdown":
                    self.peak = self.pnl()
                self._note("REARM", f"{name} after {s.trips} trip(s)")

    # --------------------------------------------------------------- filter
    def filter(self, actions: object, now: int | None = None) -> list:
        """Return only the actions that pass every check (in order)."""
        if now is not None:
            self.now = max(self.now, now)
        self._service()
        out: list = []
        try:
            seq = list(actions)  # type: ignore[call-overload]
        except TypeError:
            self._reject("?", "actions_not_iterable")
            return out
        for a in seq:
            reason = self._check(a)
            if reason is None:
                out.append(a)
            else:
                self._reject(type(a).__name__, reason)
        return out

    def _reject(self, kind: str, reason: str) -> None:
        self.counters["rej:" + reason] += 1
        self.rejections.append((self.now, kind, reason))

    def _check(self, a: object) -> str | None:
        if isinstance(a, CancelOrder):
            return self._check_cancel(a)
        if isinstance(a, PlaceOrder):
            r = self._check_new(a.client_order_id, a.instrument, a.side, a.price, a.qty, None)
            if r is None:
                self._commit_new(a.client_order_id, a.instrument, a.side, a.price, a.qty)
            return r
        if isinstance(a, ReplaceOrder):
            old = self.open.get(a.client_order_id) if isinstance(a.client_order_id, str) else None
            if old is None:
                return "unknown_order"
            r = self._check_new(a.new_client_order_id, old.instrument, old.side, a.price, a.qty, old)
            if r is None:
                old.cancel_ts = self.now
                self._commit_new(a.new_client_order_id, old.instrument, old.side, a.price, a.qty)
            return r
        return "unknown_action"

    def _check_cancel(self, a: CancelOrder) -> str | None:
        o = self.open.get(a.client_order_id) if isinstance(a.client_order_id, str) else None
        if o is None:
            return "unknown_order"
        if len(self._msgs) >= self.cfg.max_msgs_per_sec:
            return "rate_limit"
        o.cancel_ts = self.now
        self._msgs.append(self.now)
        return None

    def _check_new(self, cid, inst, side, price, qty, replacing: _Open | None) -> str | None:
        c = self.cfg
        if self.safe:
            return "safe_mode:" + ",".join(s.name for s in self.sw.values() if s.tripped)
        if type(cid) is not str or not cid:
            return "bad_client_id"
        if cid in self._seen_cids:
            return "duplicate_client_id"
        if type(inst) is not str or not isinstance(side, Side):
            return "malformed"
        if type(price) is not int or type(qty) is not int:
            return "malformed"
        if qty <= 0 or price <= 0:
            return "non_positive"
        if qty > c.max_order_qty:
            return "max_order_qty"
        if price * qty > c.max_notional:
            return "max_notional"
        fv = self.fair(inst)
        if fv is None:
            return "no_fair_value"
        if abs(price - fv) > c.price_band_ticks:
            return "price_band"
        if len(self.open) >= c.max_open_orders:
            return "max_open_orders"
        for o in self.open.values():            # includes cancel-pending and tombstones
            if o.instrument == inst and o.side is not side and (
                    price >= o.price if side is Side.BUY else price <= o.price):
                return "self_cross"
        buys, sells = self.exposure(inst)       # a replaced order stays counted (conservative)
        pos = self.pos.get(inst, 0)
        if side is Side.BUY and pos + buys + qty > c.position_limit:
            return "position_limit"
        if side is Side.SELL and pos - sells - qty < -c.position_limit:
            return "position_limit"
        if len(self._msgs) >= c.max_msgs_per_sec - c.cancel_reserve:
            return "rate_limit"
        return None

    def _commit_new(self, cid, inst, side, price, qty) -> None:
        self._seen_cids.add(cid)
        self.open[cid] = _Open(cid, inst, side, price, qty)
        self._msgs.append(self.now)

    # ------------------------------------------------------------- safety
    def safety_cancels(self, now: int | None = None) -> list[CancelOrder]:
        """While in safe mode: (re)send cancels for every order still exposed.
        Exempt from the strategy rate limit by design (reduces risk), but counted."""
        if now is not None:
            self.now = max(self.now, now)
        self._service()
        if not self.safe:
            return []
        out = []
        for o in self.open.values():
            if o.close_ts is not None:
                continue
            if o.cancel_ts is None or self.now - o.cancel_ts >= self.cfg.cancel_retry_ns:
                o.cancel_ts = self.now
                self._msgs.append(self.now)
                out.append(CancelOrder(o.cid))
        return out
