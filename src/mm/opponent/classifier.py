"""Archetype posterior: diagonal-Gaussian naive Bayes with
  * missing-feature support (NaN features are skipped, so anonymous/partial feeds work),
  * temperature scaling fit on held-out data (calibration),
  * an explicit "unknown" outcome from an out-of-distribution test.
"""
from __future__ import annotations

import json
import math

import numpy as np

UNKNOWN = "unknown"


class ArchetypeClassifier:
    def __init__(self, classes: list[str], features: list[str]) -> None:
        self.classes, self.features = list(classes), list(features)
        K, F = len(classes), len(features)
        self.mu = np.zeros((K, F))
        self.var = np.ones((K, F))
        self.prior = np.full(K, 1.0 / K)
        self.T = 1.0                     # temperature (>1 softens overconfident posteriors)
        self.ood_thr = float("inf")      # on mean per-feature squared z-distance to nearest class
        self.min_post = 0.0              # below this max posterior -> unknown

    # ------------------------------------------------------------------ fit
    def fit(self, X: np.ndarray, y: list[str], var_floor: float = 0.02) -> None:
        for k, c in enumerate(self.classes):
            Xi = X[[i for i, l in enumerate(y) if l == c]]
            for j in range(X.shape[1]):
                col = Xi[:, j][~np.isnan(Xi[:, j])]
                if len(col) >= 3:
                    self.mu[k, j] = col.mean()
                    # pooled floor keeps one-class-constant features from becoming infinite evidence
                    self.var[k, j] = max(col.var(), var_floor * max(1e-6, np.nanvar(X[:, j])))
                else:
                    self.mu[k, j] = np.nanmean(X[:, j])
                    self.var[k, j] = max(1e-6, np.nanvar(X[:, j]))

    # ------------------------------------------------------------ inference
    def loglik(self, x: np.ndarray) -> np.ndarray:
        m = ~np.isnan(x)
        d = x[m][None, :] - self.mu[:, m]
        return -0.5 * (d * d / self.var[:, m] + np.log(2 * np.pi * self.var[:, m])).sum(axis=1)

    def distance(self, x: np.ndarray) -> float:
        m = ~np.isnan(x)
        if not m.any():
            return float("inf")
        d = x[m][None, :] - self.mu[:, m]
        return float((d * d / self.var[:, m]).mean(axis=1).min())

    def posterior(self, x: np.ndarray) -> np.ndarray:
        ll = (self.loglik(x) + np.log(self.prior)) / self.T
        ll -= ll.max()
        p = np.exp(ll)
        return p / p.sum()

    def predict(self, x: np.ndarray) -> tuple[dict[str, float], str]:
        """(posterior over known classes + unknown mass, decision label)."""
        p = self.posterior(x)
        unknown = self.distance(x) > self.ood_thr or p.max() < self.min_post
        label = UNKNOWN if unknown else self.classes[int(p.argmax())]
        post = {c: float(v) for c, v in zip(self.classes, p)}
        if unknown:
            post = {c: 0.0 for c in self.classes} | {UNKNOWN: 1.0}
        else:
            post[UNKNOWN] = 0.0
        return post, label

    # ----------------------------------------------------------- calibration
    def fit_temperature(self, X: np.ndarray, y: list[str]) -> None:
        idx = np.array([self.classes.index(l) for l in y])
        best, bt = float("inf"), 1.0
        for T in np.exp(np.linspace(np.log(0.5), np.log(40), 60)):
            self.T = float(T)
            nll = -np.mean([math.log(max(1e-12, self.posterior(x)[i])) for x, i in zip(X, idx)])
            if nll < best:
                best, bt = nll, float(T)
        self.T = bt

    def fit_ood(self, X: np.ndarray, quantile: float = 0.99) -> None:
        d = np.array([self.distance(x) for x in X])
        self.ood_thr = float(np.quantile(d[np.isfinite(d)], quantile)) * 1.25

    # ------------------------------------------------------------------ io
    def to_json(self) -> str:
        return json.dumps({"classes": self.classes, "features": self.features,
                           "mu": self.mu.tolist(), "var": self.var.tolist(),
                           "prior": self.prior.tolist(), "T": self.T, "ood_thr": self.ood_thr,
                           "min_post": self.min_post})

    @staticmethod
    def from_json(s: str) -> "ArchetypeClassifier":
        d = json.loads(s)
        c = ArchetypeClassifier(d["classes"], d["features"])
        c.mu, c.var, c.prior = np.array(d["mu"]), np.array(d["var"]), np.array(d["prior"])
        c.T, c.ood_thr, c.min_post = d["T"], d["ood_thr"], d["min_post"]
        return c
