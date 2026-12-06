"""Kill switch with escalating cool-down and optional latch."""
from __future__ import annotations


class KillSwitch:
    MAX_ESCALATION = 6  # cooldown multiplier capped at 2**6

    def __init__(self, name: str, cooldown_ns: int, max_trips: int | None) -> None:
        self.name = name
        self.cooldown_ns = cooldown_ns
        self.max_trips = max_trips  # None = never latches
        self.tripped = False
        self.tripped_at = 0
        self.trips = 0
        self.reason = ""

    @property
    def latched(self) -> bool:
        return self.max_trips is not None and self.trips >= self.max_trips

    def trip(self, ts: int, reason: str) -> bool:
        """Returns True if this call newly tripped the switch."""
        if self.tripped:
            return False
        self.tripped = True
        self.tripped_at = ts
        self.trips += 1
        self.reason = reason
        return True

    def can_rearm(self, ts: int, healthy: bool) -> bool:
        if not self.tripped or self.latched or not healthy:
            return False
        mult = 2 ** min(self.trips - 1, self.MAX_ESCALATION)
        return ts - self.tripped_at >= self.cooldown_ns * mult

    def rearm(self) -> None:
        self.tripped = False

    def reset(self) -> None:
        """Manual operator reset (also clears the latch)."""
        self.tripped = False
        self.trips = 0
        self.reason = ""
