"""Risk limits. Units: price in ticks, qty in lots, time in ns, money in tick*lot."""
from __future__ import annotations

from dataclasses import dataclass

SEC = 1_000_000_000


@dataclass(frozen=True, slots=True)
class RiskConfig:
    # --- hard invariants ---
    position_limit: int            # |pos| incl. worst-case resting exposure
    max_order_qty: int
    max_notional: int              # price * qty per order
    price_band_ticks: float        # |price - fair| must be <= this
    max_msgs_per_sec: int
    cancel_reserve: int = 2        # msgs/sec kept free so cancels always fit
    max_open_orders: int = 200
    cancel_grace_ns: int = 0       # keep a cancelled order's exposure this long (late fills)
    cancel_retry_ns: int = SEC     # re-send safety cancels at this interval
    # --- kill switches ---
    max_drawdown: int = 10**12     # peak-to-trough, tick*lot
    stale_ns: int = 5 * SEC        # no market data for this long
    reject_window_ns: int = 10 * SEC
    reject_max: int = 20
    fill_window_ns: int = SEC
    fill_max: int = 200
    cooldown_ns: int = 5 * SEC     # doubles per consecutive trip (capped)
    drawdown_max_trips: int = 3    # then latched until manual reset()

    def __post_init__(self) -> None:
        for name in ("position_limit", "max_order_qty", "max_notional",
                     "max_msgs_per_sec", "max_open_orders", "reject_max",
                     "fill_max", "stale_ns", "cooldown_ns", "drawdown_max_trips"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.price_band_ticks <= 0:
            raise ValueError("price_band_ticks must be positive")
        if not 0 <= self.cancel_reserve < self.max_msgs_per_sec:
            raise ValueError("cancel_reserve must be in [0, max_msgs_per_sec)")
        if self.cancel_grace_ns < 0 or self.cancel_retry_ns <= 0:
            raise ValueError("bad cancel timing")
