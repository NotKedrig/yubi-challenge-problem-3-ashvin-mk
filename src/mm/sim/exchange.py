"""Matching venue: validates actions, drives the book, emits events.

handle() returns (recipient, channel, event) triples. recipient None means
broadcast. channel is "md" (market data) or "priv" (acks, fills): the match
loop applies a different latency to each.
"""
from __future__ import annotations

from dataclasses import dataclass

from mm.core.types import (BookDelta, CancelAck, CancelOrder, Event, OrderAck,
                           OrderReject, OwnFill, PlaceOrder, PublicTrade,
                           ReplaceOrder, Side, TimeInForce)
from mm.sim.book import LimitOrderBook, Trade

INSTRUMENT = "X"


@dataclass(frozen=True, slots=True)
class ExchangeConfig:
    lot_size: int = 1
    price_step: int = 1
    maker_fee: int = 0   # per lot, signed, negative = rebate
    taker_fee: int = 0
    stp: bool = True


class Exchange:
    def __init__(self, cfg: ExchangeConfig) -> None:
        self.cfg = cfg
        self.book = LimitOrderBook(cfg.lot_size, cfg.price_step, cfg.stp)
        self.tape: list[Trade] = []
        self._oid_of: dict[tuple[str, str], int] = {}
        self._used_cids: set[tuple[str, str]] = set()
        self._fill_seq = 0
        self.msg_counts: dict[str, int] = {}
        self.fill_log: list[tuple] = []  # (ts, owner, cid, fill_id, side, price, qty, fee, is_maker)

    def handle(self, owner: str, action: object, ts: int) -> list[tuple]:
        self.msg_counts[owner] = self.msg_counts.get(owner, 0) + 1
        if isinstance(action, PlaceOrder):
            return self._place(owner, action, ts)
        if isinstance(action, CancelOrder):
            return self._cancel(owner, action.client_order_id, ts)
        if isinstance(action, ReplaceOrder):
            return self._replace(owner, action, ts)
        return []

    # ---- place ----
    def _place(self, owner: str, a: PlaceOrder, ts: int) -> list[tuple]:
        key = (owner, a.client_order_id)
        if key in self._used_cids:
            return [(owner, "priv", OrderReject(ts, a.client_order_id, "duplicate_cid"))]
        self._used_cids.add(key)
        res = self.book.add(owner, a.client_order_id, a.side, a.price, a.qty, ts,
                            ioc=a.tif is TimeInForce.IOC,
                            post_only=a.tif is TimeInForce.POST_ONLY)
        if res.reject:
            return [(owner, "priv", OrderReject(ts, a.client_order_id, res.reject))]
        out: list[tuple] = [(owner, "priv", OrderAck(ts, a.client_order_id))]
        if res.rested:
            self._oid_of[key] = res.oid
        out += self._emit_trades(res.trades, ts)
        if res.remaining > 0 and not res.rested:
            out.append((owner, "priv", CancelAck(ts, a.client_order_id)))
        out += self._deltas(res.updates, ts)
        return out

    def _emit_trades(self, trades: list[Trade], ts: int) -> list[tuple]:
        out: list[tuple] = []
        for t in trades:
            self.tape.append(t)
            out.append((None, "md", PublicTrade(ts, INSTRUMENT, t.price, t.qty, t.aggressor)))
            taker_side = t.aggressor
            maker_side = Side.SELL if taker_side is Side.BUY else Side.BUY
            for owner, cid, side, fee_rate, is_maker in (
                (t.maker_owner, t.maker_cid, maker_side, self.cfg.maker_fee, True),
                (t.taker_owner, t.taker_cid, taker_side, self.cfg.taker_fee, False),
            ):
                self._fill_seq += 1
                fid = f"f{self._fill_seq}"
                fee = fee_rate * t.qty
                self.fill_log.append((ts, owner, cid, fid, side, t.price, t.qty, fee, is_maker))
                out.append((owner, "priv",
                            OwnFill(ts, INSTRUMENT, cid, fid, side, t.price, t.qty, fee)))
        return out

    def _deltas(self, updates: list, ts: int) -> list[tuple]:
        return [(None, "md", BookDelta(ts, INSTRUMENT, s, p, q)) for s, p, q in updates]

    # ---- cancel ----
    def _cancel(self, owner: str, cid: str, ts: int) -> list[tuple]:
        oid = self._oid_of.get((owner, cid))
        if oid is None or oid not in self.book.orders:
            return [(owner, "priv", OrderReject(ts, cid, "unknown_order"))]
        _, updates = self.book.cancel(oid)
        return [(owner, "priv", CancelAck(ts, cid))] + self._deltas(updates, ts)

    # ---- replace ----
    def _replace(self, owner: str, a: ReplaceOrder, ts: int) -> list[tuple]:
        new_key = (owner, a.new_client_order_id)
        if new_key in self._used_cids:
            return [(owner, "priv", OrderReject(ts, a.new_client_order_id, "duplicate_cid"))]
        oid = self._oid_of.get((owner, a.client_order_id))
        if oid is None or oid not in self.book.orders:
            self._used_cids.add(new_key)
            return [(owner, "priv", OrderReject(ts, a.new_client_order_id, "unknown_order"))]
        old = self.book.orders[oid]
        side, price = old.side, a.price
        # Qty-down at same price keeps priority: reduce in place, report as cancel+ack.
        if price == old.price and 0 < a.qty < old.qty and a.qty % self.cfg.lot_size == 0:
            self._used_cids.add(new_key)
            updates = self.book.reduce(oid, a.qty)
            old.cid = a.new_client_order_id
            del self._oid_of[(owner, a.client_order_id)]
            self._oid_of[new_key] = oid
            return ([(owner, "priv", CancelAck(ts, a.client_order_id)),
                     (owner, "priv", OrderAck(ts, a.new_client_order_id))]
                    + self._deltas(updates, ts))
        out = self._cancel(owner, a.client_order_id, ts)
        out += self._place(owner, PlaceOrder(a.new_client_order_id, INSTRUMENT, side,
                                             price, a.qty), ts)
        return out
