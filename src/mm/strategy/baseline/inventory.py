"""Inventory control: continuous risk-aware cost, patient flattening."""
from __future__ import annotations


def inventory_cost(u: float, k: float, curvature: float = 1.0) -> float:
    """Ticks of required extra edge to ADD inventory at normalized inventory u in [-1,1].
    Quadratic-ish: gentle near zero, steep near the limit. Sign follows u."""
    return k * u * (1.0 + curvature * abs(u))


def urgency(u: float, u0: float, u_hard: float) -> float:
    """0 below u0, ramps linearly to 1 at u_hard. Drives passive-first flattening."""
    a = abs(u)
    if a <= u0:
        return 0.0
    return min(1.0, (a - u0) / max(1e-9, u_hard - u0))
