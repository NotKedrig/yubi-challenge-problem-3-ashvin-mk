"""Shared machinery for rival agents. Rivals implement mm.core.Strategy."""
from __future__ import annotations

from typing import Any

import numpy as np

from mm.core.book_view import BookView
from mm.core.interfaces import Strategy
from mm.core.types import (BookDelta, BookSnapshot, CancelAck, CancelOrder, OrderReject,
                           OwnFill, PlaceOrder, PublicTrade, Side, Tick, TimeInForce)
from mm.sim.exchange import INSTRUMENT


class Rival(Strategy):
    """Tracks book, position and own orders; subclasses implement decide()."""
    kind = "base"

    def __init__(self, rng: np.random.Generator, params: dict[str, Any] | None = None) -> None:
        super().__init__(rng)
        self.params = params if params is not None else self.sample_params(rng)
        self.view = BookView()
        self.pos = 0
        self.open: dict[str, list] = {}   # cid -> [side, price, remaining]
        self.step = 0
        self.now = 0
        self._n = 0

    @classmethod
    def sample_params(cls, rng: np.random.Generator) -> dict[str, Any]:
        return {}

    # ---- plumbing ----
    def cid(self) -> str:
        self._n += 1
        return f"{self.kind[:3]}{self._n}"

    def on_event(self, ev):
        if self.view.apply(ev):
            return self.on_book(ev)
        if isinstance(ev, OwnFill):
            self.pos += ev.side.value * ev.qty
            o = self.open.get(ev.client_order_id)
            if o:
                o[2] -= ev.qty
                if o[2] <= 0:
                    del self.open[ev.client_order_id]
            self.on_fill(ev)
            return []
        if isinstance(ev, (CancelAck, OrderReject)):
            self.open.pop(ev.client_order_id, None)
            return []
        if isinstance(ev, PublicTrade):
            self.on_trade(ev)
            return []
        if isinstance(ev, Tick):
            self.step += 1
            self.now = ev.ts
            return list(self.decide())
        return []

    # ---- hooks ----
    def on_book(self, ev) -> list:
        return []

    def on_fill(self, ev: OwnFill) -> None:
        pass

    def on_trade(self, ev: PublicTrade) -> None:
        pass

    def decide(self) -> list:
        return []

    # ---- helpers ----
    def place(self, side: Side, price: int, qty: int,
              tif: TimeInForce = TimeInForce.GTC) -> PlaceOrder:
        c = self.cid()
        if tif is not TimeInForce.IOC:
            self.open[c] = [side, price, qty]
        return PlaceOrder(c, INSTRUMENT, side, int(price), int(qty), tif)

    def cancel_all(self) -> list:
        acts = [CancelOrder(c) for c in self.open]
        self.open.clear()  # optimistic; late fills still update position
        return acts

    def requote(self, bid: int | None, ask: int | None, bq: int, aq: int) -> list:
        """Cancel everything, then place the new quotes (loses queue priority)."""
        acts: list = self.cancel_all()
        if bid is not None and bq > 0:
            acts.append(self.place(Side.BUY, bid, bq))
        if ask is not None and aq > 0:
            acts.append(self.place(Side.SELL, ask, aq))
        return acts

    def flatten_ioc(self, chunk: int, slip: int = 30) -> list:
        """Cross the spread to reduce inventory by up to `chunk` lots."""
        if self.pos == 0:
            return []
        q = min(abs(self.pos), chunk)
        if self.pos > 0:
            b = self.view.best_bid()
            return [self.place(Side.SELL, max(1, (b if b else 1) - slip), q, TimeInForce.IOC)]
        a = self.view.best_ask()
        return [self.place(Side.BUY, (a if a else 10**6) + slip, q, TimeInForce.IOC)]
