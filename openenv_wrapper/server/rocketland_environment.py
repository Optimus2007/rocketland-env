"""RocketLand as an OpenEnv environment.

reset(seed, tier) starts a seeded flight. Each step takes the model's text reply, parses
it with the same parser the baselines and the Verifiers package use, flies the rocket for
one second and returns the next observation.

The reward is 0 until the flight ends. Then it is the benchmark score (landing and fuel only)
with ``mode="eval"``, the default, or the training reward (experimental: landing, fuel,
prediction, calibration) with ``mode="train"``. Both numbers and the training reward's parts
come back in either mode, as ``benchmark_score`` and ``reward_breakdown``.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment

from baselines.no_steering import no_steering_lands
from rocketland.config import EVAL_SEEDS, TIERS, PromptConfig, RewardConfig, SimConfig
from rocketland.episode import EpisodeStepper, TurnRecord
from rocketland.reward import compute_reward
from rocketland.score import benchmark_score
from rocketland.stats import prediction_diagnostic
from rocketland.text_interface import TextInterface

try:
    from ..models import RocketAction, RocketObservation, RocketState
except ImportError:
    from models import RocketAction, RocketObservation, RocketState


def _turn_info(rec: TurnRecord) -> dict[str, Any]:
    out = rec.output
    return {
        "format_ok": out.format_ok,
        "throttle": rec.applied_throttle,
        "gimbal_deg": rec.applied_gimbal_deg,
        "target_tilt_deg": out.target_tilt_deg,
        "predicted_alt_m": out.prediction.alt_m if out.prediction else None,
        "predicted_vz_mps": out.prediction.vz_mps if out.prediction else None,
        "confidence": out.prediction.confidence if out.prediction else None,
        "alt_err_m": rec.alt_err,
        "vz_err_mps": rec.vz_err,
        "within_tolerance": rec.hit,
        "clamped": rec.clamped,
    }


MODES = ("eval", "train")


class RocketLandEnvironment(Environment):
    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self) -> None:
        self.sim_cfg = SimConfig()
        self.reward_cfg = RewardConfig()
        self._state = RocketState(episode_id=str(uuid4()), step_count=0)
        self.stepper: EpisodeStepper | None = None
        self.iface: TextInterface | None = None
        self.text = ""
        self.mode = "eval"

    def reset(
        self,
        seed: int | None = None,
        episode_id: str | None = None,
        tier: str = "easy",
        action_mode: str = "tilt",
        max_history_turns: int = 6,
        prompt_version: str = "v1",
        mode: str = "eval",
        **kwargs: Any,
    ) -> RocketObservation:
        if tier not in TIERS:
            raise ValueError(f"tier must be one of {list(TIERS)}")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode = mode
        seed = EVAL_SEEDS[0] if seed is None else int(seed)
        tier_cfg = TIERS[tier]
        prompt_cfg = PromptConfig(
            max_history_turns=max_history_turns,
            action_mode=action_mode,
            prompt_version=prompt_version,
        )
        self.stepper = EpisodeStepper(tier_cfg, seed, cfg=self.sim_cfg)
        self.iface = TextInterface(tier_cfg, self.sim_cfg, prompt_cfg)
        self._state = RocketState(
            episode_id=episode_id or str(uuid4()), step_count=0, tier=tier, seed=seed
        )
        return self._observe(reward=0.0)

    def step(self, action: RocketAction, **kwargs: Any) -> RocketObservation:  # type: ignore[override]
        if self.stepper is None or self.iface is None:
            raise RuntimeError("call reset() first")
        if self.stepper.done:
            raise RuntimeError("episode is over, call reset()")
        out = self.iface.to_output(action.reply, self.text)
        rec = self.stepper.apply(out)
        self.iface.remember(rec)
        self._state.step_count += 1
        if not self.stepper.done:
            return self._observe(reward=0.0, last=rec)
        result = self.stepper.result()
        r = compute_reward(result, self.reward_cfg)
        score = benchmark_score(result)
        d = prediction_diagnostic([result], self.sim_cfg, n_boot=1)
        diagnostics = {k: d[k] for k in ("hit_rate", "constant_speed_hit_rate") if d[k] is not None}
        self._state.done = True
        self._state.outcome = self.stepper.sim.outcome.value
        return self._observe(
            reward=r.total if self.mode == "train" else score,
            last=rec,
            breakdown=r.to_dict(),
            score=score,
            diagnostics=diagnostics,
        )

    def _observe(
        self,
        reward: float,
        last: TurnRecord | None = None,
        breakdown: dict | None = None,
        score: float | None = None,
        diagnostics: dict[str, float] | None = None,
    ) -> RocketObservation:
        assert self.stepper is not None and self.iface is not None
        done = self.stepper.done
        s = self.stepper.state
        if not done:
            self.text = self.iface.observation(self.stepper.policy_input())
            messages = self.iface.messages(self.text)
        else:
            self.text, messages = "", []
        return RocketObservation(
            text=self.text,
            messages=messages,
            tier=self._state.tier,
            seed=self._state.seed,
            turn=self.stepper.sim.turn,
            telemetry={k: float(v) for k, v in asdict(s).items()},
            last_turn=_turn_info(last) if last else {},
            outcome=self.stepper.sim.outcome.value if done else None,
            benchmark_score=score,
            no_steering_landed=(
                no_steering_lands(self._state.tier, self._state.seed, self.sim_cfg)
                if done
                else None
            ),
            prediction_diagnostic=diagnostics or {},
            reward_breakdown={k: float(v) for k, v in (breakdown or {}).items()},
            done=done,
            reward=reward,
        )

    @property
    def state(self) -> RocketState:
        return self._state
