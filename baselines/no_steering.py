"""The "no steering" baseline: a soft descent that never leans and ignores the pad.

It is to landing rates what the constant speed guess is to prediction hits. Some flights
start right above the pad and need no steering at all, so a landing rate only shows that a
policy can steer if it beats this one on the same seeds.

It flies through the text interface like a model: telemetry text in, JSON reply out.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from functools import cache

from rocketland.config import TIERS, SimConfig
from rocketland.episode import PolicyInput, PolicyOutput, run_episode
from rocketland.text_interface import LLMPolicy, Messages

CFG = SimConfig()
_TELEMETRY = re.compile(
    r"\| alt (-?[\d.]+) m \|.*?\| vz (-?[\d.]+) m/s \|.*?fuel (\d+)%", re.DOTALL
)


@dataclass(frozen=True)
class Telemetry:
    alt: float
    vz: float
    mass: float


def read_telemetry(messages: Messages) -> Telemetry:
    """Altitude, vertical speed and mass, from the text of the current observation."""
    m = _TELEMETRY.search(messages[-1]["content"])
    if m is None:
        raise ValueError("no telemetry in the last message")
    alt, vz, fuel_pct = (float(g) for g in m.groups())
    return Telemetry(alt, vz, CFG.dry_mass + CFG.fuel_capacity * fuel_pct / 100.0)


def forecast(s: Telemetry, throttle: float) -> tuple[float, float]:
    """Altitude and vertical speed one second from now for an upright rocket."""
    accel = throttle * CFG.T_max / s.mass - CFG.g - CFG.drag_coeff * s.vz
    return s.alt + s.vz + 0.5 * accel, s.vz + accel


def write_reply(throttle: float, alt: float, vz: float, confidence: float) -> str:
    """An upright reply in the format the prompt asks for."""
    return json.dumps(
        {
            "predict": {"alt_m": alt, "vz_mps": vz, "confidence": confidence},
            "throttle": throttle,
            "tilt_deg": 0.0,
        }
    )


def soft_descent(messages: Messages) -> str:
    s = read_telemetry(messages)
    target = -max(1.0, min(0.35 * s.alt, math.sqrt(12.0 * s.alt)))
    wanted = (target - s.vz + CFG.g + CFG.drag_coeff * s.vz) * s.mass / CFG.T_max
    throttle = min(max(wanted, 0.0), 1.0)
    if throttle < CFG.min_throttle:
        throttle = 0.0 if s.alt > 30.0 else CFG.min_throttle
    return write_reply(throttle, *forecast(s, throttle), 1.0)


class NoSteering:
    """One instance per episode."""

    def __init__(self) -> None:
        self.pilot: LLMPolicy | None = None

    def __call__(self, inp: PolicyInput) -> PolicyOutput:
        if self.pilot is None:
            self.pilot = LLMPolicy(soft_descent, inp.tier, inp.cfg)
        return self.pilot(inp)


@cache
def no_steering_lands(tier: str, seed: int, cfg: SimConfig = CFG) -> bool:
    """Would the no steering baseline have landed this flight?"""
    return run_episode(NoSteering(), TIERS[tier], seed, cfg=cfg).success
