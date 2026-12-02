"""Random baseline: uniform throttle and gimbal, prediction = current state (SPEC section 7)."""

from __future__ import annotations

import numpy as np

from rocketland.episode import PolicyInput, PolicyOutput, Prediction


class RandomPolicy:
    def __init__(self, seed: int) -> None:
        # offset so the policy stream never equals the episode stream for the same seed
        self.rng = np.random.default_rng([seed, 7])

    def __call__(self, inp: PolicyInput) -> PolicyOutput:
        cfg = inp.cfg
        throttle = float(self.rng.uniform(0.0, 1.0))
        gimbal = float(self.rng.uniform(-cfg.max_gimbal_deg, cfg.max_gimbal_deg))
        s = inp.state
        return PolicyOutput(
            throttle=throttle,
            gimbal_deg=gimbal,
            prediction=Prediction(alt_m=s.z, vz_mps=s.vz, confidence=0.5),
        )
