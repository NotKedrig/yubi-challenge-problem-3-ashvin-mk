"""The two boundaries of the system.

ExchangeAdapter: the ONLY place that knows the venue protocol.
Strategy: pure decision logic; sees only mm.core.types.

The strategy package must never import from mm.adapters (enforced by a test).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable, Sequence

import numpy as np

from mm.core.types import Action, Event


class ExchangeAdapter(ABC):
    """Venue connection (live, simulated, or replay)."""

    @abstractmethod
    def poll(self) -> Sequence[Event]:
        """Return all events since the last call, in venue order. May be empty."""

    @abstractmethod
    def submit(self, actions: Iterable[Action]) -> None:
        """Send actions. Rejections come back later as OrderReject events."""

    @abstractmethod
    def now(self) -> int:
        """Current time in ns (venue clock, or simulated clock)."""

    @abstractmethod
    def done(self) -> bool:
        """True when the session is over."""


class Strategy(ABC):
    """Exchange-agnostic. All randomness comes from the rng passed in."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng

    @abstractmethod
    def on_event(self, event: Event) -> Sequence[Action]:
        """Consume one event, return zero or more actions. Must be deterministic
        given the event sequence and the seeded rng."""
