"""Online opponent model.

Two modes, chosen by what the feed offers:
  attributed : records carry participant ids  -> per-participant archetype posterior
  aggregate  : anonymous L2 only (public deltas + trades) -> ONE "market" source;
               archetype classification is explicitly NOT attempted (a mixture of
               unknown agents is not an archetype); only continuous estimates are given.
Every estimate carries a sufficiency flag and a standard error from window-to-window spread.
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np

from mm.opponent.anonymous import BookDiffer
from mm.opponent.classifier import UNKNOWN, ArchetypeClassifier
from mm.opponent.features import FEATURES, compute_features
from mm.opponent.records import MARKET, AddRec, CancelRec, StepRec, TradeRec

MIN_FEATURES = 4        # a window needs this many measurable features to count
MIN_WINDOWS = 2         # and this many windows before we call an estimate sufficient


@dataclass
class Estimate:
    source: str
    mode: str                                   # "attributed" | "aggregate"
    n_windows: int = 0
    sufficient: bool = False
    identifiable: bool = True
    label: str = "unidentified"
    posterior: dict[str, float] = field(default_factory=dict)
    behavior: dict[str, tuple[float, float]] = field(default_factory=dict)  # name -> (mean, se)
    periodic: bool | None = None
    period_ms: float | None = None


class OpponentModel:
    def __init__(self, clf: ArchetypeClassifier | None, dt_ns: int, window_steps: int = 1000,
                 attributed: bool = False, forget: float = 0.7, periodic_R: float = 0.5) -> None:
        self.clf, self.dt_ns, self.window_ns = clf, dt_ns, window_steps * dt_ns
        self.attributed, self.forget, self.periodic_R = attributed, forget, periodic_R
        self.differ = BookDiffer()
        self._reset_buffers()
        self._t0: int | None = None
        self.hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=8))
        self.logpost: dict[str, np.ndarray] = {}
        self.nwin: dict[str, int] = defaultdict(int)
        self.period: dict[str, float] = {}

    def _reset_buffers(self) -> None:
        self.adds: list = []
        self.cancels: list = []
        self.trades: list = []
        self.steps: list = []

    # ---- feeds ----
    def on_md(self, ev) -> None:
        """Anonymous public feed (BookSnapshot/BookDelta/PublicTrade)."""
        if self.attributed:
            return                                  # attributed mode ignores anonymous diffs
        for r in self.differ.on_event(ev):
            self._add(r)

    def on_record(self, r) -> None:
        """Attributed feed (needs participant ids on adds/cancels/trades)."""
        if self.attributed:
            self._add(r)

    def _add(self, r) -> None:
        if isinstance(r, AddRec):
            self.adds.append(r)
        elif isinstance(r, CancelRec):
            self.cancels.append(r)
        elif isinstance(r, TradeRec):
            self.trades.append(r)

    def on_step(self, st: StepRec) -> None:
        if self._t0 is None:
            self._t0 = st.ts
        self.steps.append(st)
        if st.ts - self._t0 >= self.window_ns:
            self._finish_window()
            self._t0 = st.ts

    # ---- window -> estimates ----
    def _finish_window(self) -> None:
        sources = ([r.source for r in self.adds] + [r.source for r in self.cancels]
                   + [r.maker for r in self.trades if r.maker] + [r.taker for r in self.trades if r.taker])
        srcs = sorted(set(sources)) if self.attributed else [MARKET]
        for s in srcs:
            if self.attributed:
                f = compute_features(s, [r for r in self.adds if r.source == s],
                                     [r for r in self.cancels if r.source == s], self.trades,
                                     self.steps, self.dt_ns)
            else:
                f = compute_features(MARKET, self.adds, self.cancels, self.trades, self.steps, self.dt_ns)
            x = np.array([f[k] for k in FEATURES])
            if int((~np.isnan(x)).sum()) < MIN_FEATURES:
                continue
            self.hist[s].append(x)
            self.nwin[s] += 1
            if not math.isnan(f["period_ms"]):
                self.period[s] = f["period_ms"]
            if self.attributed and self.clf is not None:
                ll = (self.clf.loglik(x) + np.log(self.clf.prior)) / self.clf.T
                prev = self.logpost.get(s, np.zeros(len(self.clf.classes)))
                self.logpost[s] = self.forget * prev + ll
        self._reset_buffers()

    def estimates(self) -> dict[str, Estimate]:
        out: dict[str, Estimate] = {}
        for s, hist in self.hist.items():
            X = np.array(hist)
            est = Estimate(s, "attributed" if self.attributed else "aggregate", self.nwin[s])
            est.sufficient = self.nwin[s] >= MIN_WINDOWS
            for j, name in enumerate(FEATURES):
                col = X[:, j][~np.isnan(X[:, j])]
                if len(col):
                    se = float(col.std(ddof=1) / math.sqrt(len(col))) if len(col) > 1 else float("inf")
                    est.behavior[name] = (float(col.mean()), se)
            R = est.behavior.get("period_R")
            if R is not None and est.sufficient:
                est.periodic = R[0] >= self.periodic_R
                est.period_ms = self.period.get(s) if est.periodic else None
            if not self.attributed or self.clf is None:
                est.identifiable = False
                est.label = "unidentifiable (aggregate feed)"
            elif est.sufficient:
                lp = self.logpost[s] - self.logpost[s].max()
                p = np.exp(lp) / np.exp(lp).sum()
                latest = X[-1]
                post, label = self.clf.predict(latest)
                if label == UNKNOWN:
                    est.posterior, est.label = post, UNKNOWN
                else:
                    est.posterior = {c: float(v) for c, v in zip(self.clf.classes, p)} | {UNKNOWN: 0.0}
                    est.label = self.clf.classes[int(p.argmax())]
            else:
                est.label = "insufficient data"
            out[s] = est
        return out
