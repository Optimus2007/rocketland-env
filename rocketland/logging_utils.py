"""JSONL replay logs (SPEC section 11).

One file per episode at runs/<run_name>/episodes/<tier>_<seed>.jsonl with a header line,
one line per physics step, one line per decision turn and a result footer. The viewer and
the Blender script read nothing else, so keep this format stable.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

if TYPE_CHECKING:
    from rocketland.config import SimConfig, TierConfig
    from rocketland.episode import EpisodeResult, TurnRecord
    from rocketland.sim import AppliedAction, State, TraceStep
    from rocketland.tiers import InitialConditions

STEP_DECIMALS = 4


def _r(v: float | None, nd: int = STEP_DECIMALS) -> float | None:
    if v is None:
        return None
    return round(float(v), nd)


def episode_path(run_dir: str | Path, tier: str, seed: int) -> Path:
    return Path(run_dir) / "episodes" / f"{tier}_{seed}.jsonl"


class EpisodeLogger:
    def __init__(self, path: str | Path, model: str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.model = model
        self._f: IO[str] | None = self.path.open("w", encoding="utf-8")

    def _write(self, obj: dict[str, Any]) -> None:
        assert self._f is not None, "logger already closed"
        self._f.write(json.dumps(obj, separators=(",", ":")) + "\n")

    def header(
        self, cfg: SimConfig, tier: TierConfig, seed: int, initial: InitialConditions
    ) -> None:
        self._write(
            {
                "type": "header",
                "model": self.model,
                "tier": tier.name,
                "seed": seed,
                "config": {"sim": dataclasses.asdict(cfg), "tier": dataclasses.asdict(tier)},
                "initial": dataclasses.asdict(initial),
            }
        )

    def initial_state(self, s: State, wind: float) -> None:
        self._write(
            {
                "type": "step",
                "t": _r(s.t),
                "x": _r(s.x),
                "z": _r(s.z),
                "theta": _r(s.theta),
                "vx": _r(s.vx),
                "vz": _r(s.vz),
                "omega": _r(s.omega),
                "throttle": 0.0,
                "gimbal_deg": 0.0,
                "fuel": _r(s.fuel),
                "wind": _r(wind),
            }
        )

    def steps(self, trace: tuple[TraceStep, ...]) -> None:
        for st in trace:
            self._write(
                {
                    "type": "step",
                    "t": _r(st.t),
                    "x": _r(st.x),
                    "z": _r(st.z),
                    "theta": _r(st.theta),
                    "vx": _r(st.vx),
                    "vz": _r(st.vz),
                    "omega": _r(st.omega),
                    "throttle": _r(st.throttle),
                    "gimbal_deg": _r(st.gimbal_deg),
                    "fuel": _r(st.fuel),
                    "wind": _r(st.wind),
                }
            )

    def turn(self, rec: TurnRecord, action: AppliedAction) -> None:
        out = rec.output
        pred = out.prediction
        self._write(
            {
                "type": "turn",
                "turn": rec.turn,
                "t": _r(rec.t),
                "observation": out.observation,
                "reply": out.reply,
                "reasoning": out.reasoning,
                "action": {
                    "throttle": action.throttle,
                    "gimbal_deg": action.gimbal_deg,
                    "requested_throttle": action.requested_throttle,
                    "requested_gimbal_deg": action.requested_gimbal_deg,
                    "target_tilt_deg": action.target_tilt_deg,
                    "clamped": action.clamped,
                    "snapped": action.throttle_snapped,
                },
                "prediction": None if pred is None else dataclasses.asdict(pred),
                "pred_error": {"alt_m": _r(rec.alt_err), "vz_mps": _r(rec.vz_err)},
                "hit": rec.hit,
                "format_ok": out.format_ok,
                "parser_clamped": list(out.clamped_fields),
                "wind_obs": _r(rec.wind_obs),
            }
        )

    def result(self, res: EpisodeResult, reward: dict | None = None) -> None:
        td = res.touchdown
        self._write(
            {
                "type": "result",
                "outcome": res.outcome.value,
                "touchdown": None
                if td is None
                else {
                    "t": _r(td.t),
                    "x": _r(td.x),
                    "vx": _r(td.vx),
                    "vz": _r(td.vz),
                    "theta_deg": _r(math.degrees(td.theta)),
                    "omega_degps": _r(math.degrees(td.omega)),
                    "impact_speed": _r(td.impact_speed),
                },
                "turns": res.turns,
                "fuel_start": _r(res.fuel_start),
                "fuel_end": _r(res.fuel_end),
                "n_clamps": res.n_clamps,
                "format_error_rate": res.format_error_rate,
                "reward": reward,
            }
        )

    def close(self) -> None:
        if self._f is not None:
            self._f.close()
            self._f = None


def read_episode(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
