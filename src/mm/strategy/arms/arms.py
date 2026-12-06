"""Exploit arms (Phase 6). Each arm has an explicit trigger, an action, an exposure budget,
an expected-edge estimate and a kill condition (the controller's sequential test).

Arms never place orders themselves: they set bounded overlays on the baseline
(`edge_mult`, `fade_side`, `fade_extra`), so every order still goes through the baseline's
inventory control and the Phase 3 risk gate. Budgets are therefore additive to, not a
replacement for, the gate's hard limits.
"""
from __future__ import annotations

MS = 1_000_000


class Arm:
    name = "base"
    budget_lots = 0              # max extra resting lots this arm may add
    expected_edge = 0.0          # prior expected edge (ticks/window), replaced by measurement

    def update(self, strat) -> None:
        """Observe the strategy's public state; refresh trigger status."""

    def active(self) -> bool:
        return False

    def apply(self, strat) -> None:
        strat.edge_mult, strat.fade_side, strat.fade_extra = 1.0, 0, 0


class ForcedFlattenFade(Arm):
    """H2. Trigger: >=3 same-direction aggressor prints of equal size within 500 ms
    (price-insensitive, regular: the signature of a hard-limit flattener).
    Action: lean passively against it (bid into forced selling, offer into forced buying),
    one tick more aggressive and up to `budget_lots` extra size on that side."""
    name = "fade"
    budget_lots = 3
    expected_edge = 1.0
    hold_steps = 40

    def __init__(self) -> None:
        self.runs: list[tuple[int, int, int]] = []     # (ts, aggressor, qty)
        self.side = 0
        self.until = -1

    def on_trade(self, ts: int, aggressor: int, qty: int, step: int) -> None:
        if aggressor == 0:
            return
        self.runs = [r for r in self.runs if ts - r[0] < 500 * MS] + [(ts, aggressor, qty)]
        if (len(self.runs) >= 3 and len({r[1] for r in self.runs[-3:]}) == 1
                and len({r[2] for r in self.runs[-3:]}) == 1):
            self.side = -aggressor                    # we take the other side of the forced flow
            self.until = step + self.hold_steps

    def update(self, strat) -> None:
        if strat.step > self.until:
            self.side = 0

    def active(self) -> bool:
        return self.side != 0

    def apply(self, strat) -> None:
        strat.edge_mult = 1.0
        strat.fade_side = self.side
        strat.fade_extra = self.budget_lots if self.side else 0


class VolLag(Arm):
    """H6. Trigger: fast volatility has fallen well below slow volatility (a shock is over)
    while rivals' EWMA spreads are still wide. Action: shrink our required edge by 30% so we
    quote inside their stale-wide spread. The adverse-selection model still sets the floor."""
    name = "vol_lag"
    budget_lots = 0
    expected_edge = 0.5

    def __init__(self) -> None:
        self.on = False

    def update(self, strat) -> None:
        ratio = (strat.v_fast / max(strat.v_slow, 1e-9)) ** 0.5
        self.on = ratio < 0.6

    def active(self) -> bool:
        return self.on

    def apply(self, strat) -> None:
        strat.edge_mult = 0.7 if self.on else 1.0
        strat.fade_side, strat.fade_extra = 0, 0
