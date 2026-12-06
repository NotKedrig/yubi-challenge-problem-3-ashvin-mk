"""Anonymous feed: turn public BookDelta / PublicTrade events into MARKET-source records.

Level diffs cannot say WHO added or cancelled, only that qty at a price changed, so
every record gets source="market". Removals that coincide with a trade at that price
are fills, not cancels.
"""
from __future__ import annotations

from mm.core.types import BookDelta, BookSnapshot, PublicTrade, Side
from mm.opponent.records import MARKET, AddRec, CancelRec, TradeRec


class BookDiffer:
    def __init__(self) -> None:
        self.levels: dict[tuple[int, int], int] = {}
        self._traded: dict[int, int] = {}      # price -> qty traded since last delta batch
        self._trade_ts = -1

    def on_event(self, ev) -> list:
        out: list = []
        if isinstance(ev, BookSnapshot):
            self.levels = {(1, l.price): l.qty for l in ev.bids}
            self.levels.update({(-1, l.price): l.qty for l in ev.asks})
        elif isinstance(ev, PublicTrade):
            if ev.ts != self._trade_ts:
                self._traded.clear()
                self._trade_ts = ev.ts
            self._traded[ev.price] = self._traded.get(ev.price, 0) + ev.qty
            out.append(TradeRec(ev.ts, ev.price, ev.qty,
                                0 if ev.aggressor is None else ev.aggressor.value, None, None))
        elif isinstance(ev, BookDelta):
            key = (1 if ev.side is Side.BUY else -1, ev.price)
            old = self.levels.get(key, 0)
            if ev.new_qty > 0:
                self.levels[key] = ev.new_qty
            else:
                self.levels.pop(key, None)
            d = ev.new_qty - old
            if d > 0:
                out.append(AddRec(ev.ts, MARKET, key[0], ev.price, d, None))
            elif d < 0:
                filled = self._traded.get(ev.price, 0) if ev.ts == self._trade_ts else 0
                canc = -d - filled
                if canc > 0:
                    out.append(CancelRec(ev.ts, MARKET, None, key[0], ev.price, canc))
        return out
