"""Quote engine: ladder slots per side, minimal cancel/replace, robust to silent drops.

The risk gate can drop an action without telling us, so nothing is assumed live
until its OrderAck. Unacked slots expire; replaced/cancelled orders sit in
`retiring` and are re-cancelled until the venue confirms them dead.
"""
from __future__ import annotations

from dataclasses import dataclass

from mm.core.types import CancelOrder, PlaceOrder, ReplaceOrder, Side

INSTRUMENT = "X"


@dataclass(slots=True)
class Slot:
    cid: str
    price: int
    qty: int            # remaining
    sent_ts: int
    changed_step: int
    acked: bool = False


class QuoteEngine:
    def __init__(self, levels: int, ack_timeout_ns: int, prefix: str = "bl") -> None:
        self.levels = levels
        self.ack_timeout_ns = ack_timeout_ns
        self.prefix = prefix
        self.live: dict[int, list[Slot | None]] = {1: [None] * levels, -1: [None] * levels}
        self.by_cid: dict[str, tuple[int, int]] = {}
        self.retiring: dict[str, list[int]] = {}   # cid -> [last_cancel_ts, retries, remaining_qty]
        self.max_retries = 3
        self._n = 0
        self.msgs = 0

    def _cid(self) -> str:
        self._n += 1
        return f"{self.prefix}{self._n}"

    def resting(self, sign: int) -> int:
        return sum(s.qty for s in self.live[sign] if s is not None)

    def has_any(self) -> bool:
        return any(s is not None for side in self.live.values() for s in side)

    # ---- events ----
    def on_ack(self, cid: str, now: int) -> list:
        loc = self.by_cid.get(cid)
        if loc is not None:
            slot = self.live[loc[0]][loc[1]]
            if slot is not None and slot.cid == cid:
                slot.acked = True
            return []
        if cid in self.retiring or not cid.startswith(self.prefix):
            return []
        # An order we already gave up on (ack timeout) came alive: kill it.
        self.retiring[cid] = [now, 1, 10**9]
        self.msgs += 1
        return [CancelOrder(cid)]

    def on_fill(self, cid: str, qty: int) -> None:
        loc = self.by_cid.get(cid)
        if loc is None:
            t = self.retiring.get(cid)
            if t is not None:
                t[2] -= qty
                if t[2] <= 0:
                    del self.retiring[cid]       # fully filled while being replaced
            return
        slot = self.live[loc[0]][loc[1]]
        if slot is not None and slot.cid == cid:
            slot.qty -= qty
            if slot.qty <= 0:
                self._drop(loc[0], loc[1])

    def on_dead(self, cid: str) -> None:
        """CancelAck or OrderReject: the order is gone."""
        self.retiring.pop(cid, None)
        loc = self.by_cid.get(cid)
        if loc is not None:
            slot = self.live[loc[0]][loc[1]]
            if slot is not None and slot.cid == cid:
                self._drop(loc[0], loc[1])

    def _drop(self, sign: int, level: int) -> None:
        slot = self.live[sign][level]
        if slot is not None:
            self.by_cid.pop(slot.cid, None)
            self.live[sign][level] = None

    def _retire(self, slot: Slot, now: int) -> None:
        self.by_cid.pop(slot.cid, None)
        self.retiring[slot.cid] = [now, 0, slot.qty]

    # ---- housekeeping ----
    def housekeeping(self, now: int) -> list:
        acts: list = []
        for sign in (1, -1):
            for i, s in enumerate(self.live[sign]):
                if s is not None and not s.acked and now - s.sent_ts > self.ack_timeout_ns:
                    self._drop(sign, i)          # assume it never reached the venue
        for cid, t in list(self.retiring.items()):
            if now - t[0] > self.ack_timeout_ns:
                if t[1] >= self.max_retries:
                    del self.retiring[cid]       # give up: the venue/gate never confirmed it
                    continue
                t[0], t[1] = now, t[1] + 1
                self.msgs += 1
                acts.append(CancelOrder(cid))
        return acts

    def cancel_all(self, now: int) -> list:
        acts: list = []
        for sign in (1, -1):
            for i, s in enumerate(self.live[sign]):
                if s is not None:
                    self._retire(s, now)
                    self.retiring[s.cid][1] = 1
                    self.live[sign][i] = None
                    self.msgs += 1
                    acts.append(CancelOrder(s.cid))
        return acts

    # ---- reconcile ----
    def reconcile(self, sign: int, desired: list, now: int, step: int,
                  hysteresis: int, min_gap: int) -> list:
        """desired[i] is (price, qty) or None. Returns the minimal action set."""
        acts: list = []
        side = Side.BUY if sign > 0 else Side.SELL
        for i in range(self.levels):
            want = desired[i] if i < len(desired) else None
            slot = self.live[sign][i]
            if want is None:
                if slot is not None:
                    self._retire(slot, now)
                    self.retiring[slot.cid][1] = 1
                    self.live[sign][i] = None
                    self.msgs += 1
                    acts.append(CancelOrder(slot.cid))
                continue
            price, qty = want
            if slot is None:
                cid = self._cid()
                self.live[sign][i] = Slot(cid, price, qty, now, step)
                self.by_cid[cid] = (sign, i)
                self.msgs += 1
                acts.append(PlaceOrder(cid, INSTRUMENT, side, price, qty))
                continue
            too_aggressive = slot.price > price if sign > 0 else slot.price < price
            moved = slot.price != price
            qty_low = slot.qty * 2 < qty
            if not qty_low:
                if not moved:
                    continue
                if not too_aggressive and (abs(slot.price - price) <= hysteresis
                                           or step - slot.changed_step < min_gap):
                    continue
            cid = self._cid()
            self._retire(slot, now)
            self.live[sign][i] = Slot(cid, price, qty, now, step)
            self.by_cid[cid] = (sign, i)
            self.msgs += 1
            acts.append(ReplaceOrder(slot.cid, cid, price, qty))
        return acts
