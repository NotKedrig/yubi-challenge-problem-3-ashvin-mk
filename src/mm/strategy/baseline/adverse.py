"""Online adverse-selection model: recursive least squares with forgetting.

Target y = s * (mid_{t+h} - mid_t) for a (real or virtual) fill on side s
(+1 = we bought, -1 = we sold). y < 0 means the fill was adversely selected.
Features are measured at quote time. No offline training: weights start at a
prior and adapt as fills / public trades arrive, with exponential forgetting.
"""
from __future__ import annotations

import numpy as np

N_FEATURES = 8
FEATURE_NAMES = ("bias", "s*flow", "s*last_trade", "s*depth_imb", "spread", "log_vol_ratio",
                 "log_since_trade", "s*run")


class OnlineRLS:
    def __init__(self, n: int = N_FEATURES, lam: float = 0.999, delta: float = 3.0,
                 prior_bias: float = -0.3) -> None:
        self.n, self.lam, self.delta = n, lam, delta
        self.w = np.zeros(n)
        self.w[0] = prior_bias           # prior: fills are mildly adverse
        self.P = np.eye(n) * delta
        self.count = 0

    def predict(self, phi: np.ndarray) -> float:
        return max(-8.0, min(8.0, float(self.w @ phi)))

    def update(self, phi: np.ndarray, y: float, weight: float = 1.0) -> None:
        y = max(-20.0, min(20.0, y))     # robustify against jumps
        Pphi = self.P @ phi
        denom = self.lam + weight * float(phi @ Pphi)
        k = weight * Pphi / denom
        self.w += k * (y - self.w @ phi)
        self.P = (self.P - np.outer(k, Pphi)) / self.lam
        # Bound P per coordinate (anti-windup) so directions that are not being excited
        # cannot blow up under forgetting, without shrinking directions that are learned.
        d = np.sqrt(np.minimum(1.0, self.delta / np.maximum(np.diag(self.P), 1e-12)))
        self.P = self.P * np.outer(d, d)
        self.count += 1


def build_features(side: int, flow: float, last_trade: float, imb: float, spread: float,
                   vol_ratio: float, since_trade_steps: float, run: float) -> np.ndarray:
    return np.array([
        1.0,
        side * flow,
        side * last_trade,
        side * imb,
        min(spread, 10.0) / 4.0,
        float(np.log(max(0.25, min(4.0, vol_ratio)))),
        float(np.log1p(max(0.0, since_trade_steps))) / 3.0,
        side * max(-5.0, min(5.0, run)) / 5.0,
    ])
