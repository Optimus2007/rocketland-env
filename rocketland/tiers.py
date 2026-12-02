"""Seeded initial condition sampling per tier (SPEC section 6).

Every random number in an episode comes from one ``numpy.random.SeedSequence`` built from
the episode seed. It is split into independent streams so that, for example, reading the
wind sensor never changes what the wind actually does.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from rocketland.config import EVAL_SEEDS, TRAIN_SEEDS, SimConfig, TierConfig


@dataclass(frozen=True)
class InitialConditions:
    x: float
    z: float
    vx: float
    vz: float
    theta: float  # rad
    omega: float  # rad/s
    fuel: float  # kg
    wind_mean: float  # m/s^2
    dry_mass: float  # kg, includes hidden variation
    T_max: float  # N, includes hidden variation


@dataclass(frozen=True)
class EpisodeStreams:
    """Independent random generators for one episode."""

    initial: np.random.Generator
    wind: np.random.Generator
    observation: np.random.Generator


def episode_streams(seed: int) -> EpisodeStreams:
    ss = np.random.SeedSequence(seed)
    a, b, c = ss.spawn(3)
    return EpisodeStreams(
        initial=np.random.default_rng(a),
        wind=np.random.default_rng(b),
        observation=np.random.default_rng(c),
    )


def _uniform(rng: np.random.Generator, lo_hi: tuple[float, float]) -> float:
    lo, hi = lo_hi
    return float(rng.uniform(lo, hi))


def sample_initial(cfg: SimConfig, tier: TierConfig, rng: np.random.Generator) -> InitialConditions:
    """Draw one episode's starting state. The order of draws is fixed, keep it that way."""
    z = _uniform(rng, tier.alt)
    x = _uniform(rng, tier.x)
    vz = _uniform(rng, tier.vz)
    vx = _uniform(rng, tier.vx)
    theta = math.radians(_uniform(rng, tier.tilt_deg))
    wind_mean = float(rng.uniform(-tier.wind_mean_max, tier.wind_mean_max))
    v = tier.hidden_variation
    mass_scale = float(rng.uniform(1.0 - v, 1.0 + v))
    thrust_scale = float(rng.uniform(1.0 - v, 1.0 + v))
    return InitialConditions(
        x=x,
        z=z,
        vx=vx,
        vz=vz,
        theta=theta,
        omega=0.0,
        fuel=cfg.fuel_capacity * tier.fuel_frac,
        wind_mean=wind_mean,
        dry_mass=cfg.dry_mass * mass_scale,
        T_max=cfg.T_max * thrust_scale,
    )


def eval_seeds() -> list[int]:
    return list(EVAL_SEEDS)


def train_seeds() -> list[int]:
    return list(TRAIN_SEEDS)
