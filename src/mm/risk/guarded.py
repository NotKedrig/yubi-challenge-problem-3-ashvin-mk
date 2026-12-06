"""GuardedStrategy: the only object an adapter should ever be given.

Wraps an inner Strategy and a RiskGate. Nothing the inner strategy returns
reaches the venue except through gate.filter(). Never raises: on any internal
exception it cancels everything it knows about and latches safe mode.
"""
from __future__ import annotations

import logging
from typing import Sequence

from mm.core.interfaces import Strategy
from mm.core.types import Action, CancelOrder, Event
from mm.risk.gate import RiskGate

log = logging.getLogger("mm.risk")


class GuardedStrategy(Strategy):
    def __init__(self, inner: Strategy, gate: RiskGate) -> None:
        super().__init__(inner.rng)
        self.inner, self.gate = inner, gate

    def on_event(self, event: Event) -> Sequence[Action]:
        ts = getattr(event, "ts", None)
        ts = ts if type(ts) is int else None
        try:
            self.gate.observe(event)
        except Exception as e:  # gate state may now be corrupt: stop trading
            log.exception("gate.observe failed")
            return self._fail(f"observe: {e!r}", ts)
        raw: Sequence = ()
        try:
            raw = list(self.inner.on_event(event) or ())
        except Exception as e:
            log.exception("strategy failed")
            self.gate.enter_safe(f"strategy: {e!r}", ts)
        try:
            out = self.gate.filter(raw, ts)
            seen = {a.client_order_id for a in out if isinstance(a, CancelOrder)}
            for c in self.gate.safety_cancels(ts):
                if c.client_order_id not in seen:
                    out.append(c)
            return out
        except Exception as e:
            log.exception("gate.filter failed")
            return self._fail(f"filter: {e!r}", ts)

    def _fail(self, reason: str, ts: int | None) -> list[Action]:
        """Last resort: latch safe mode and cancel every order we believe is open."""
        try:
            self.gate.enter_safe(reason, ts)
        except Exception:
            pass
        try:
            return [CancelOrder(cid) for cid in list(self.gate.open)]
        except Exception:
            return []
