"""Metrics. All PnL math is exact integer arithmetic in doubled-tick units
(2*mid) until the final division, so the accounting identity holds exactly:

    PnL = spread_capture + inventory_carry - fees

spread_capture = sum_f s*q*(mid_at_fill - price)   (>0 when we trade better than mid)
inventory_carry = sum_t pos_t * (mid_{t+1} - mid_t) (pos_t = position after step t fills)
Adverse selection at horizon h is reported separately as the markout
sum_f s*q*(mid_{t_f+h} - mid_{t_f}) (negative = fills were followed by adverse moves).
"event" horizons are sim steps (one mid sample per step).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mm.sim.match import AgentRecord


@dataclass(slots=True)
class Summary:
    pnl: float
    spread_capture: float
    carry: float
    fees: float
    markout: dict
    sharpe: float
    max_drawdown: float
    inv_mean_abs: float
    inv_p05: float
    inv_p95: float
    inv_max_abs: int
    fill_rate: float          # fills per message sent
    quote_uptime: float
    order_to_trade: float


def decompose2(rec: AgentRecord, mid2: np.ndarray) -> tuple[int, int, int, int]:
    """Exact doubled-units (pnl2, spread2, carry2, fees2)."""
    spread2 = sum(s * q * (int(mid2[step]) - 2 * price) for step, _, s, price, q, _, _ in rec.fills)
    pos = rec.pos_series.astype(np.int64)
    carry2 = int(np.sum(pos[:-1] * np.diff(mid2)))
    fees2 = 2 * rec.fees
    pnl2 = int(rec.equity2[-1])
    return pnl2, spread2, carry2, fees2


def markouts(rec: AgentRecord, mid2: np.ndarray, horizons=(1, 5, 20)) -> dict:
    out = {}
    n = len(mid2)
    for h in horizons:
        tot2, cnt = 0, 0
        for step, _, s, _, q, _, _ in rec.fills:
            j = min(step + h, n - 1)
            tot2 += s * q * (int(mid2[j]) - int(mid2[step]))
            cnt += q
        out[h] = (tot2 / 2) / cnt if cnt else 0.0   # ticks per lot
    return out


def summarize(rec: AgentRecord, mid2: np.ndarray) -> Summary:
    pnl2, sp2, carry2, fees2 = decompose2(rec, mid2)
    eq = rec.equity2.astype(np.float64) / 2
    inc = np.diff(eq)
    sd = inc.std()
    sharpe = float(inc.mean() / sd * np.sqrt(len(inc))) if sd > 0 else 0.0
    dd = float(np.max(np.maximum.accumulate(eq) - eq))
    pos = rec.pos_series
    return Summary(
        pnl=pnl2 / 2, spread_capture=sp2 / 2, carry=carry2 / 2, fees=fees2 / 2,
        markout=markouts(rec, mid2), sharpe=sharpe, max_drawdown=dd,
        inv_mean_abs=float(np.abs(pos).mean()), inv_p05=float(np.percentile(pos, 5)),
        inv_p95=float(np.percentile(pos, 95)), inv_max_abs=int(np.abs(pos).max()),
        fill_rate=rec.fills_n / rec.msgs if rec.msgs else 0.0,
        quote_uptime=rec.quote_up / len(mid2),
        order_to_trade=rec.msgs / rec.fills_n if rec.fills_n else float("inf"))
