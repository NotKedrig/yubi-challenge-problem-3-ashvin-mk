"""Exchange-agnostic domain types.

Prices and quantities are integers (ticks and lots) so accounting is exact.
Adapters convert to and from the venue's native representation. Nothing in
this module may import adapter code.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Side(Enum):
    BUY = 1
    SELL = -1


class TimeInForce(Enum):
    GTC = "gtc"
    IOC = "ioc"
    POST_ONLY = "post_only"  # UNCONFIRMED: venue may not support


# ---- market data / feedback events (adapter -> strategy) -------------------

@dataclass(frozen=True, slots=True)
class Level:
    price: int  # ticks
    qty: int    # lots


@dataclass(frozen=True, slots=True)
class BookSnapshot:
    ts: int  # nanoseconds, venue clock
    instrument: str
    bids: tuple[Level, ...]  # best first
    asks: tuple[Level, ...]  # best first


@dataclass(frozen=True, slots=True)
class BookDelta:
    ts: int
    instrument: str
    side: Side
    price: int
    new_qty: int  # absolute resting qty at level after update; 0 removes level


@dataclass(frozen=True, slots=True)
class PublicTrade:
    ts: int
    instrument: str
    price: int
    qty: int
    aggressor: Side | None  # None if venue does not disclose


@dataclass(frozen=True, slots=True)
class OwnFill:
    ts: int
    instrument: str
    client_order_id: str
    fill_id: str  # unique per fill; used to reject double-counting
    side: Side
    price: int
    qty: int
    fee: int  # signed, in price-tick*lot units; negative = rebate


@dataclass(frozen=True, slots=True)
class OrderAck:
    ts: int
    client_order_id: str


@dataclass(frozen=True, slots=True)
class OrderReject:
    ts: int
    client_order_id: str
    reason: str


@dataclass(frozen=True, slots=True)
class CancelAck:
    ts: int
    client_order_id: str


@dataclass(frozen=True, slots=True)
class Tick:
    """Wall/venue clock heartbeat so the strategy can act without market data."""
    ts: int


Event = (BookSnapshot | BookDelta | PublicTrade | OwnFill
         | OrderAck | OrderReject | CancelAck | Tick)


# ---- actions (strategy -> adapter) ------------------------------------------

@dataclass(frozen=True, slots=True)
class PlaceOrder:
    client_order_id: str
    instrument: str
    side: Side
    price: int
    qty: int
    tif: TimeInForce = TimeInForce.GTC


@dataclass(frozen=True, slots=True)
class CancelOrder:
    client_order_id: str


@dataclass(frozen=True, slots=True)
class ReplaceOrder:
    client_order_id: str      # order being replaced
    new_client_order_id: str
    price: int
    qty: int


Action = PlaceOrder | CancelOrder | ReplaceOrder
