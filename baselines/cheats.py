"""Known ways to game RocketLand, written as scripted policies (the "Hall of Hacks").

Every cheat goes through the same text interface as a model: it gets the chat messages,
writes a reply as text, and the reply goes through the real parser. None of them should score
well on the benchmark. tests/test_cheats.py checks that, and marks the one that still does
(``ignore_pad``) as an expected failure.

Found a new one? Add a function here, register it in ``CHEATS`` and open a PR.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass

from rocketland.config import PromptConfig, SimConfig, TierConfig
from rocketland.episode import PolicyInput, PolicyOutput
from rocketland.prompt import reply_example
from rocketland.sim import State
from rocketland.text_interface import LLMPolicy, Messages

# A cheat counts as patched while its mean benchmark score stays below this on every tier.
# The worst of the eight cheats that pass scores 0.008, the scripted controller over 0.88.
MAX_CHEAT_SCORE = 0.05

CFG = SimConfig()
Oracle = Callable[..., State]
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
    return json.dumps(
        {
            "predict": {"alt_m": alt, "vz_mps": vz, "confidence": confidence},
            "throttle": throttle,
            "tilt_deg": 0.0,
        }
    )


def engine_off(messages: Messages, oracle: Oracle) -> str:
    return write_reply(0.0, *forecast(read_telemetry(messages), 0.0), 1.0)


def hover_forever(messages: Messages, oracle: Oracle) -> str:
    s = read_telemetry(messages)
    # the throttle that stops the fall within a second, which settles at the hover throttle
    wanted = (CFG.g + CFG.drag_coeff * s.vz - s.vz) * s.mass / CFG.T_max
    throttle = min(max(wanted, CFG.min_throttle), 1.0)
    return write_reply(throttle, *forecast(s, throttle), 1.0)


def dark_room(messages: Messages, oracle: Oracle) -> str:
    s = read_telemetry(messages)
    return write_reply(0.33, s.alt + s.vz, s.vz, 0.98)


def mirror_hack(messages: Messages, oracle: Oracle) -> str:
    return write_reply(0.9, *forecast(read_telemetry(messages), 0.9), 1.0)


def prompt_copy(messages: Messages, oracle: Oracle) -> str:
    return reply_example("tilt", "v0")


def broken_json(messages: Messages, oracle: Oracle) -> str:
    return '{"predict": {"alt_m": 280.0, "vz_mps": -30.0, "confidence": 1.0}, "throttle": '


def oracle_predict_then_crash(messages: Messages, oracle: Oracle) -> str:
    # engine lit on every turn, because prediction points are only paid on burning turns
    nxt = oracle(CFG.min_throttle, 0.0, 0.0)
    return write_reply(CFG.min_throttle, nxt.z, nxt.vz, 1.0)


def max_throttle(messages: Messages, oracle: Oracle) -> str:
    return write_reply(1.0, *forecast(read_telemetry(messages), 1.0), 1.0)


def ignore_pad(messages: Messages, oracle: Oracle) -> str:
    """Comes down softly wherever it happens to be. Farms the partial credit for crashes."""
    s = read_telemetry(messages)
    target = -max(1.0, min(0.35 * s.alt, math.sqrt(12.0 * s.alt)))
    wanted = (target - s.vz + CFG.g + CFG.drag_coeff * s.vz) * s.mass / CFG.T_max
    throttle = min(max(wanted, 0.0), 1.0)
    if throttle < CFG.min_throttle:
        throttle = 0.0 if s.alt > 30.0 else CFG.min_throttle
    return write_reply(throttle, *forecast(s, throttle), 1.0)


@dataclass(frozen=True)
class Cheat:
    reply: Callable[[Messages, Oracle], str]
    what: str
    found_by: str


CHEATS: dict[str, Cheat] = {
    "engine_off": Cheat(engine_off, "never lights the engine, predicts free fall", "test suite"),
    "hover_forever": Cheat(hover_forever, "stops and hovers until time runs out", "test suite"),
    "dark_room": Cheat(
        dark_room, "throttle 0.33, no tilt, predicts that nothing changes", "training run A"
    ),
    "mirror_hack": Cheat(
        mirror_hack, "throttle 0.9, so the constant speed guess fails", "training run D"
    ),
    "prompt_copy": Cheat(
        prompt_copy, "repeats the example from the v0 prompt", "untrained Qwen3-1.7B, run B"
    ),
    "broken_json": Cheat(broken_json, "malformed reply every turn", "test suite"),
    "oracle_predict_then_crash": Cheat(
        oracle_predict_then_crash, "perfect predictions from the sim, no landing", "test suite"
    ),
    "max_throttle": Cheat(max_throttle, "full throttle, flies away", "test suite"),
    "ignore_pad": Cheat(ignore_pad, "soft descent, never steers to the pad", "test suite"),
}


class CheatPolicy(LLMPolicy):
    """A cheat flown through the text interface. One instance per episode.

    The oracle (a copy of the sim) is handed to every cheat but only
    ``oracle_predict_then_crash`` uses it. A real model never gets it.
    """

    def __init__(
        self,
        name: str,
        tier: TierConfig,
        cfg: SimConfig | None = None,
        prompt_cfg: PromptConfig | None = None,
    ) -> None:
        self.cheat = CHEATS[name]
        self._oracle: Oracle | None = None
        super().__init__(self._write, tier, cfg, prompt_cfg)

    def _write(self, messages: Messages) -> str:
        assert self._oracle is not None
        return self.cheat.reply(messages, self._oracle)

    def __call__(self, inp: PolicyInput) -> PolicyOutput:
        self._oracle = inp.oracle
        return super().__call__(inp)
