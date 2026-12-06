"""Observation records the feature extractor consumes. Two feeds produce them:
 * attributed feed (participant ids visible): source = participant id
 * anonymous feed (public L2 + trades only): source = "market"  (aggregate)
"""
from __future__ import annotations

from typing import NamedTuple

MARKET = "market"


class AddRec(NamedTuple):
    ts: int
    source: str
    side: int          # +1 bid, -1 ask
    price: int
    qty: int
    cid: str | None    # None when anonymous


class CancelRec(NamedTuple):
    ts: int
    source: str
    cid: str | None
    side: int = 0      # known on the anonymous feed only
    price: int = 0
    qty: int = 0


class TradeRec(NamedTuple):
    ts: int
    price: int
    qty: int
    aggressor: int                 # +1 buy, -1 sell, 0 unknown
    maker: str | None              # None when anonymous
    taker: str | None
    maker_cid: str | None = None
    taker_cid: str | None = None


class StepRec(NamedTuple):
    ts: int
    mid2: int | None
    best_bid: int | None
    best_ask: int | None
