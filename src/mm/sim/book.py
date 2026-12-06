"""Limit order book: price-time priority, partial fills, STP, lot/tick checks.

Integer prices (ticks) and quantities (lots) only. Deterministic: no clocks,
no randomness, no hashing-order dependence (dict insertion order is stable).
"""
from __future__ import annotations

import heapq
from collections import deque
from typing import NamedTuple

from mm.core.types import Side


class Order:
    __slots__ = ("oid", "owner", "cid", "side", "price", "qty", "ts")

    def __init__(self, oid: int, owner: str, cid: str, side: Side,
                 price: int, qty: int, ts: int) -> None:
        self.oid, self.owner, self.cid = oid, owner, cid
        self.side, self.price, self.qty, self.ts = side, price, qty, ts


class Trade(NamedTuple):
    seq: int
    ts: int
    price: int
    qty: int
    aggressor: Side
    maker_oid: int
    taker_oid: int
    maker_owner: str
    taker_owner: str
    maker_cid: str
    taker_cid: str


class AddResult(NamedTuple):
    trades: list
    rested: bool
    remaining: int          # unfilled qty (resting if rested, else cancelled)
    stp_cancelled: bool
    reject: str | None
    updates: list           # [(Side, price, new_qty)] level changes, final values
    oid: int = 0


class LimitOrderBook:
    def __init__(self, lot_size: int = 1, price_step: int = 1, stp: bool = True) -> None:
        self.lot_size, self.price_step, self.stp = lot_size, price_step, stp
        self.bids: dict[int, deque[Order]] = {}
        self.asks: dict[int, deque[Order]] = {}
        self.bid_qty: dict[int, int] = {}
        self.ask_qty: dict[int, int] = {}
        self._bid_heap: list[int] = []   # negated prices
        self._ask_heap: list[int] = []
        self.orders: dict[int, Order] = {}
        self._next_oid = 1
        self._trade_seq = 0

    # ---- queries ----
    def best_bid(self) -> int | None:
        h = self._bid_heap
        while h and -h[0] not in self.bids:
            heapq.heappop(h)
        return -h[0] if h else None

    def best_ask(self) -> int | None:
        h = self._ask_heap
        while h and h[0] not in self.asks:
            heapq.heappop(h)
        return h[0] if h else None

    def level_qty(self, side: Side, price: int) -> int:
        return (self.bid_qty if side is Side.BUY else self.ask_qty).get(price, 0)

    # ---- mutation ----
    def add(self, owner: str, cid: str, side: Side, price: int, qty: int, ts: int,
            ioc: bool = False, post_only: bool = False) -> AddResult:
        if type(qty) is not int or qty <= 0 or qty % self.lot_size:
            return AddResult([], False, 0, False, "bad_qty", [])
        if type(price) is not int or price <= 0 or price % self.price_step:
            return AddResult([], False, 0, False, "bad_price", [])
        touched: dict[tuple[Side, int], None] = {}
        if post_only:
            opp = self.best_ask() if side is Side.BUY else self.best_bid()
            if opp is not None and (price >= opp if side is Side.BUY else price <= opp):
                return AddResult([], False, qty, False, "would_cross", [])
        oid = self._next_oid
        self._next_oid += 1
        order = Order(oid, owner, cid, side, price, qty, ts)
        trades: list[Trade] = []
        stp_hit = False
        opp_levels = self.asks if side is Side.BUY else self.bids
        opp_qty = self.ask_qty if side is Side.BUY else self.bid_qty
        opp_side = Side.SELL if side is Side.BUY else Side.BUY
        while order.qty > 0:
            best = self.best_ask() if side is Side.BUY else self.best_bid()
            if best is None or (best > price if side is Side.BUY else best < price):
                break
            level = opp_levels[best]
            maker = level[0]
            if self.stp and maker.owner == owner:
                stp_hit = True          # cancel-newest: drop incoming remainder
                break
            q = min(order.qty, maker.qty)
            maker.qty -= q
            order.qty -= q
            opp_qty[best] -= q
            touched[(opp_side, best)] = None
            self._trade_seq += 1
            trades.append(Trade(self._trade_seq, ts, best, q, side, maker.oid, oid,
                                maker.owner, owner, maker.cid, cid))
            if maker.qty == 0:
                level.popleft()
                del self.orders[maker.oid]
                if not level:
                    del opp_levels[best]
                    del opp_qty[best]
        rested = False
        if order.qty > 0 and not ioc and not stp_hit:
            self._rest(order)
            touched[(side, price)] = None
            rested = True
        updates = [(s, p, self.level_qty(s, p)) for (s, p) in touched]
        return AddResult(trades, rested, order.qty, stp_hit, None, updates, oid)

    def _rest(self, o: Order) -> None:
        levels = self.bids if o.side is Side.BUY else self.asks
        qty = self.bid_qty if o.side is Side.BUY else self.ask_qty
        if o.price not in levels:
            levels[o.price] = deque()
            qty[o.price] = 0
            heapq.heappush(self._bid_heap if o.side is Side.BUY else self._ask_heap,
                           -o.price if o.side is Side.BUY else o.price)
        levels[o.price].append(o)
        qty[o.price] += o.qty
        self.orders[o.oid] = o

    def cancel(self, oid: int) -> tuple[Order | None, list]:
        o = self.orders.pop(oid, None)
        if o is None:
            return None, []
        levels = self.bids if o.side is Side.BUY else self.asks
        qty = self.bid_qty if o.side is Side.BUY else self.ask_qty
        level = levels[o.price]
        level.remove(o)
        qty[o.price] -= o.qty
        if not level:
            del levels[o.price]
            del qty[o.price]
        return o, [(o.side, o.price, self.level_qty(o.side, o.price))]

    def reduce(self, oid: int, new_qty: int) -> list:
        """Reduce resting qty in place (keeps queue priority)."""
        o = self.orders[oid]
        assert 0 < new_qty < o.qty
        qty = self.bid_qty if o.side is Side.BUY else self.ask_qty
        qty[o.price] -= o.qty - new_qty
        o.qty = new_qty
        return [(o.side, o.price, qty[o.price])]

    # ---- invariants (used by tests) ----
    def check_invariants(self) -> None:
        bb, ba = self.best_bid(), self.best_ask()
        assert bb is None or ba is None or bb < ba, f"crossed book {bb}/{ba}"
        seen = 0
        for levels, qty in ((self.bids, self.bid_qty), (self.asks, self.ask_qty)):
            assert levels.keys() == qty.keys()
            for p, dq in levels.items():
                assert dq, "empty level retained"
                assert qty[p] == sum(o.qty for o in dq), "level qty mismatch"
                oids = [o.oid for o in dq]
                assert oids == sorted(oids), "FIFO violated"
                assert all(o.price == p and o.qty > 0 for o in dq)
                seen += len(dq)
        assert seen == len(self.orders), "order index mismatch"
