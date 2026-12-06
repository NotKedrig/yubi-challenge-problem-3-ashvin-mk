"""Contextual bandit over arm profiles: discounted Gaussian Thompson sampling.

 * context = volatility regime bucket (calm / stressed)
 * "base" (plain baseline) is always available and is the fallback
 * exploration is bounded: non-base arms may use at most `max_explore` of windows
 * a sequential z-test disables an arm whose realized reward is statistically below the
   baseline's in the same context (it is re-enabled after `cooldown` windows)
 * every decision is logged (context, arm, sampled values, reason)
"""
from __future__ import annotations

import math

import numpy as np


class ArmController:
    def __init__(self, arms: list[str], rng: np.random.Generator, discount: float = 0.97,
                 max_explore: float = 0.4, min_n: int = 6, z_kill: float = 1.64,
                 cooldown: int = 10, prior_sd: float = 50.0) -> None:
        self.arms = ["base"] + [a for a in arms if a != "base"]
        self.rng, self.gamma = rng, discount
        self.max_explore, self.min_n, self.z_kill, self.cooldown = max_explore, min_n, z_kill, cooldown
        self.prior_sd = prior_sd
        self.stats: dict[tuple[int, str], list[float]] = {}   # (ctx, arm) -> [w, sum, sumsq]
        self.disabled_until: dict[tuple[int, str], int] = {}
        self.t = 0
        self.n_explore = 0
        self.log: list[dict] = []

    def _s(self, ctx: int, arm: str) -> list[float]:
        return self.stats.setdefault((ctx, arm), [0.0, 0.0, 0.0])

    def mean_se(self, ctx: int, arm: str) -> tuple[float, float, float]:
        w, s, ss = self._s(ctx, arm)
        if w < 1e-9:
            return 0.0, self.prior_sd, 0.0
        mu = s / w
        var = max(ss / w - mu * mu, 1e-6)
        n_eff = w
        return mu, math.sqrt(var / max(n_eff, 1.0)), n_eff

    def update(self, ctx: int, arm: str, reward: float) -> None:
        for (c, a), st in self.stats.items():          # discount everything: non-stationary
            st[0] *= self.gamma; st[1] *= self.gamma; st[2] *= self.gamma
        st = self._s(ctx, arm)
        st[0] += 1.0; st[1] += reward; st[2] += reward * reward
        # sequential kill test vs base in the same context
        if arm != "base":
            mu, se, n = self.mean_se(ctx, arm)
            mb, seb, nb = self.mean_se(ctx, "base")
            if n >= self.min_n and nb >= 2:
                z = (mu - mb) / math.sqrt(se * se + seb * seb + 1e-12)
                if z < -self.z_kill:
                    self.disabled_until[(ctx, arm)] = self.t + self.cooldown
                    self.log.append(dict(t=self.t, ctx=ctx, arm=arm, event="disabled", z=round(z, 2)))

    def choose(self, ctx: int) -> str:
        self.t += 1
        samples: dict[str, float] = {}
        for a in self.arms:
            if self.disabled_until.get((ctx, a), -1) > self.t:
                continue
            mu, se, n = self.mean_se(ctx, a)
            sd = se if n >= 2 else self.prior_sd
            samples[a] = float(self.rng.normal(mu, sd))
        if not samples:
            samples["base"] = 0.0
        best = max(samples, key=samples.get)
        reason = "thompson"
        if best != "base":
            if self.n_explore + 1 > self.max_explore * self.t:     # bounded exploration
                best, reason = "base", "explore_cap"
            else:
                self.n_explore += 1
        self.log.append(dict(t=self.t, ctx=ctx, arm=best, reason=reason,
                             samples={k: round(v, 1) for k, v in samples.items()}))
        return best
