"""Behavioural features for one source over one window, from public-feed records.

Anything that cannot be computed from the records available (e.g. own-quote
asymmetry on an anonymous feed) is NaN, and the classifier skips NaN features.
"""
from __future__ import annotations

import math

import numpy as np

from mm.opponent.records import AddRec, CancelRec, StepRec, TradeRec

MS = 1_000_000
FEATURES = ("log_med_gap", "gap_cv", "period_R", "log_add_rate", "log_lifetime", "asym_mean",
            "asym_std", "half_spread", "spread_vol_corr", "penny_frac", "log_size_mean",
            "size_cv", "uptime", "taker_share", "run_frac", "n_levels", "reactive")
NAN = float("nan")
PERIOD_GRID_MS = np.arange(30, 405, 5, dtype=float)


def _bursts(times: np.ndarray, merge_ns: int) -> np.ndarray:
    """Collapse adds within merge_ns of the burst start into one refresh event."""
    if len(times) == 0:
        return times
    out = [times[0]]
    for t in times[1:]:
        if t - out[-1] > merge_ns:
            out.append(t)
    return np.array(out)


def periodicity(times_ns: np.ndarray) -> tuple[float, float]:
    """(strength R in [0,1], period in ms). Rayleigh statistic over a period grid."""
    if len(times_ns) < 8:
        return NAN, NAN
    t = times_ns / MS
    ang = 2 * np.pi * t[:, None] / PERIOD_GRID_MS[None, :]
    R = np.abs(np.exp(1j * ang).mean(axis=0))
    best = float(R.max())
    # For exactly periodic events every SUB-multiple P/m scores as high as P, while multiples
    # 2P, 3P decohere. So the fundamental is the LARGEST period that is still near-best.
    period = float(PERIOD_GRID_MS[np.nonzero(R >= 0.95 * best)[0].max()])
    return best, period


def compute_features(source: str, adds: list[AddRec], cancels: list[CancelRec],
                     trades: list[TradeRec], steps: list[StepRec], dt_ns: int) -> dict[str, float]:
    f = {k: NAN for k in FEATURES}
    f["period_ms"] = NAN          # continuous estimate, not a classifier feature
    if len(steps) < 10:
        return f
    attributed = source != "market"
    span_s = max(1e-9, (steps[-1].ts - steps[0].ts) / 1e9)
    mids = [None if s.mid2 is None else s.mid2 / 2 for s in steps]
    step_ts = np.array([s.ts for s in steps])

    def step_at(ts: int) -> int:
        return max(0, int(np.searchsorted(step_ts, ts, side="right")) - 1)

    # ---- add cadence ----
    near = []
    for a in adds:
        i = step_at(a.ts)
        m = mids[i]
        if m is not None and abs(a.price - m) <= (6 if attributed else 4):
            near.append(a)
    times = np.array([a.ts for a in near], dtype=float)
    f["log_add_rate"] = math.log((len(near) + 1) / span_s)
    bt = _bursts(times, 5 * MS)
    if len(bt) >= 6:
        gaps = np.diff(bt) / MS
        f["log_med_gap"] = math.log(max(1.0, float(np.median(gaps))))
        f["gap_cv"] = float(gaps.std() / max(gaps.mean(), 1e-9))
        f["period_R"], f["period_ms"] = periodicity(bt)
    # ---- size ----
    if len(near) >= 5:
        q = np.array([a.qty for a in near], dtype=float)
        f["log_size_mean"] = math.log(q.mean())
        f["size_cv"] = float(q.std() / q.mean())
    # ---- penny jumping ----
    pj = tot = 0
    for a in near:
        st = steps[step_at(a.ts)]
        if st.best_bid is None or st.best_ask is None:
            continue
        ref = st.best_bid if a.side > 0 else st.best_ask
        if abs(a.price - ref) <= 3:
            tot += 1
            pj += int(a.price == ref + a.side)
    if tot >= 5:
        f["penny_frac"] = pj / tot
    # ---- reactivity: adds shortly after >=1 tick moves vs chance ----
    mv = np.array([False] + [mids[i] is not None and mids[i - 1] is not None
                             and abs(mids[i] - mids[i - 1]) >= 1.0 for i in range(1, len(mids))])
    post = np.zeros(len(mids), dtype=bool)
    for i in np.nonzero(mv)[0]:
        post[i:i + 3] = True
    if len(near) >= 8:
        f["reactive"] = float(np.mean([post[step_at(a.ts)] for a in near]) - post.mean())
    # ---- public-trade runs (works anonymous) ----
    src_tr = [t for t in trades if (not attributed) or t.taker == source]
    if len(src_tr) >= 6:
        in_run = np.zeros(len(src_tr), dtype=bool)
        i = 0
        while i < len(src_tr):
            j = i
            while (j + 1 < len(src_tr) and src_tr[j + 1].aggressor == src_tr[i].aggressor
                   and src_tr[j + 1].ts - src_tr[j].ts < 500 * MS
                   and (attributed or src_tr[j + 1].qty == src_tr[i].qty)):
                j += 1
            if j - i + 1 >= 3:
                in_run[i:j + 1] = True
            i = j + 1
        f["run_frac"] = float(in_run.mean())
    if not attributed:
        return f
    # ---- attributed-only: own quote state, lifetimes, taker share ----
    live: dict[str, tuple[int, int, int]] = {}
    born: dict[str, int] = {}
    life: list[float] = []
    ev: list[tuple[int, int, object]] = []
    ev += [(a.ts, 1, a) for a in adds]
    ev += [(c.ts, 1, c) for c in cancels]
    ev += [(t.ts, 1, t) for t in trades if t.maker == source]
    ev.sort(key=lambda e: e[0])
    asym, half, vol_hist, n_lv = [], [], [], []
    vol = 0.0
    k = 0
    up = 0
    last_mid = None
    for si, st in enumerate(steps):
        while k < len(ev) and ev[k][0] <= st.ts:
            e = ev[k][2]
            if isinstance(e, AddRec):
                live[e.cid] = (e.side, e.price, e.qty)
                born[e.cid] = e.ts
            elif isinstance(e, CancelRec):
                live.pop(e.cid, None)
                if e.cid in born:
                    life.append((e.ts - born.pop(e.cid)) / MS)
            else:  # trade where we are maker
                cur = live.get(e.maker_cid)
                if cur is not None:
                    left = cur[2] - e.qty
                    if left > 0:
                        live[e.maker_cid] = (cur[0], cur[1], left)
                    else:
                        live.pop(e.maker_cid, None)
            k += 1
        m = mids[si]
        if m is None:
            continue
        if last_mid is not None:
            vol = 0.9 * vol + 0.1 * abs(m - last_mid)
        last_mid = m
        bids = [p for s, p, _ in live.values() if s > 0]
        asks = [p for s, p, _ in live.values() if s < 0]
        if bids and asks:
            bo, ao = m - max(bids), min(asks) - m
            if bo + ao > 0.5:
                up += 1
                asym.append((ao - bo) / (ao + bo))
                half.append((ao + bo) / 2)
                vol_hist.append(vol)
                n_lv.append((len(bids) + len(asks)) / 2)
    f["uptime"] = up / len(steps)
    if len(asym) >= 20:
        f["asym_mean"] = float(np.mean(asym))
        f["asym_std"] = float(np.std(asym))
        f["half_spread"] = float(np.mean(half))
        f["n_levels"] = float(np.mean(n_lv))
        h, v = np.array(half), np.array(vol_hist)
        if h.std() > 1e-9 and v.std() > 1e-9:
            f["spread_vol_corr"] = float(np.corrcoef(h, v)[0, 1])
    if len(life) >= 5:
        f["log_lifetime"] = math.log(max(1.0, float(np.median(life))))
    n_tk = sum(1 for t in trades if t.taker == source)
    n_mk = sum(1 for t in trades if t.maker == source)
    if n_tk + n_mk >= 5:
        f["taker_share"] = n_tk / (n_tk + n_mk)
    return f
