"""Latent fundamental: regime-switching diffusion + jumps + OU microstructure noise."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LOW, HIGH, TREND = 0, 1, 2


@dataclass(frozen=True, slots=True)
class ProcessParams:
    p0: float = 10_000.0
    dt_s: float = 0.01
    vol_low: float = 4.0         # ticks / sqrt(s)
    vol_high: float = 15.0
    p_low_to_high: float = 0.0004  # per step
    p_high_to_low: float = 0.002
    p_to_trend: float = 0.0003
    p_trend_end: float = 0.001
    trend_drift: float = 10.0    # ticks / s in TREND regime (sign random)
    jump_rate: float = 0.02      # per second
    jump_std: float = 25.0       # ticks
    noise_theta: float = 5.0     # OU reversion per second
    noise_sigma: float = 3.0     # ticks / sqrt(s)

    @staticmethod
    def sample(rng: np.random.Generator) -> "ProcessParams":
        return ProcessParams(
            vol_low=float(rng.uniform(2, 6)), vol_high=float(rng.uniform(8, 25)),
            p_low_to_high=float(rng.uniform(0.0001, 0.001)),
            p_high_to_low=float(rng.uniform(0.001, 0.005)),
            p_to_trend=float(rng.uniform(0.0001, 0.0008)),
            trend_drift=float(rng.uniform(3, 20)),
            jump_rate=float(rng.uniform(0.005, 0.05)), jump_std=float(rng.uniform(10, 50)),
            noise_theta=float(rng.uniform(2, 10)), noise_sigma=float(rng.uniform(1, 5)))


@dataclass(slots=True)
class Path:
    fundamental: np.ndarray   # float ticks
    noise: np.ndarray         # OU micro-noise, ticks
    regime: np.ndarray        # int8


def generate_path(rng: np.random.Generator, n: int, p: ProcessParams) -> Path:
    sq = np.sqrt(p.dt_s)
    z = rng.standard_normal(n)
    zn = rng.standard_normal(n)
    u = rng.random(n)
    jumps = rng.random(n) < p.jump_rate * p.dt_s
    jump_sz = rng.normal(0.0, p.jump_std, n)
    sign = np.where(rng.random(n) < 0.5, -1.0, 1.0)
    f = np.empty(n)
    nz = np.empty(n)
    reg = np.empty(n, dtype=np.int8)
    f[0], nz[0], r, tdir = p.p0, 0.0, LOW, 1.0
    for i in range(1, n):
        if r == LOW:
            if u[i] < p.p_low_to_high:
                r = HIGH
            elif u[i] > 1 - p.p_to_trend:
                r, tdir = TREND, sign[i]
        elif r == HIGH:
            if u[i] < p.p_high_to_low:
                r = LOW
        elif u[i] < p.p_trend_end:
            r = LOW
        vol = p.vol_high if r == HIGH else p.vol_low
        drift = p.trend_drift * tdir if r == TREND else 0.0
        f[i] = f[i - 1] + drift * p.dt_s + vol * sq * z[i] + (jump_sz[i] if jumps[i] else 0.0)
        nz[i] = nz[i - 1] * (1 - p.noise_theta * p.dt_s) + p.noise_sigma * sq * zn[i]
        reg[i] = r
    reg[0] = LOW
    return Path(f, nz, reg)
