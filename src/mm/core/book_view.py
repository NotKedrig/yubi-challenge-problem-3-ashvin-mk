"""Exchange-agnostic order book view built from BookSnapshot/BookDelta events."""
from __future__ import annotations

from mm.core.types import BookDelta, BookSnapshot, Side


class BookView:
    def __init__(self) -> None:
        self.bids: dict[int, int] = {}
        self.asks: dict[int, int] = {}
        self.last_ts = 0

    def apply(self, ev: object) -> bool:
        """Apply a book event. Returns True if the event was a book event."""
        if isinstance(ev, BookSnapshot):
            self.bids = {l.price: l.qty for l in ev.bids if l.qty > 0}
            self.asks = {l.price: l.qty for l in ev.asks if l.qty > 0}
            self.last_ts = ev.ts
            return True
        if isinstance(ev, BookDelta):
            side = self.bids if ev.side is Side.BUY else self.asks
            if ev.new_qty > 0:
                side[ev.price] = ev.new_qty
            else:
                side.pop(ev.price, None)
            self.last_ts = ev.ts
            return True
        return False

    def best_bid(self) -> int | None:
        return max(self.bids) if self.bids else None

    def best_ask(self) -> int | None:
        return min(self.asks) if self.asks else None

    def mid2(self) -> int | None:
        """2*mid, exact integer."""
        b, a = self.best_bid(), self.best_ask()
        return None if b is None or a is None else b + a

    def mid(self) -> float | None:
        m = self.mid2()
        return None if m is None else m / 2

    def spread(self) -> int | None:
        b, a = self.best_bid(), self.best_ask()
        return None if b is None or a is None else a - b

    def microprice(self) -> float | None:
        b, a = self.best_bid(), self.best_ask()
        if b is None or a is None:
            return None
        qb, qa = self.bids[b], self.asks[a]
        return (a * qb + b * qa) / (qb + qa)

    def depth(self, side: Side, k: int = 3) -> int:
        d = self.bids if side is Side.BUY else self.asks
        prices = sorted(d, reverse=side is Side.BUY)[:k]
        return sum(d[p] for p in prices)

    def imbalance(self, k: int = 3) -> float:
        qb, qa = self.depth(Side.BUY, k), self.depth(Side.SELL, k)
        return 0.0 if qb + qa == 0 else (qb - qa) / (qb + qa)
