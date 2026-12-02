"""Horizontal wind as an Ornstein Uhlenbeck process (SPEC section 4.5).

The wind is a horizontal acceleration in m/s^2. It wanders around a per episode mean and
gets pulled back toward it with time constant ``tau``. ``sigma`` is the long run standard
deviation of the wind around the mean, so the noise term is scaled by sqrt(2 / tau).
"""

from __future__ import annotations

import math

import numpy as np


class OUWind:
    def __init__(self, mean: float, sigma: float, tau: float, rng: np.random.Generator) -> None:
        if tau <= 0:
            raise ValueError("tau must be positive")
        self.mean = float(mean)
        self.sigma = float(sigma)
        self.tau = float(tau)
        self.rng = rng
        self.value = float(mean)  # start at the mean

    def step(self, dt: float) -> float:
        """Advance the wind by ``dt`` seconds and return the new value."""
        if self.sigma == 0.0:
            # no gusts, still relax toward the mean (a no op when we start there)
            self.value += -(self.value - self.mean) / self.tau * dt
            return self.value
        noise = self.rng.standard_normal()
        self.value += (
            -(self.value - self.mean) / self.tau * dt
            + self.sigma * math.sqrt(2.0 / self.tau) * math.sqrt(dt) * noise
        )
        return self.value
