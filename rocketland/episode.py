"""Run one episode for any policy (SPEC section 7: every baseline goes through here).

A policy is any callable that takes a ``PolicyInput`` and returns a ``PolicyOutput``.
Scripted controllers fill in the action directly. LLM policies (M2) will build a text
observation, parse the reply and set ``reply`` and ``format_ok``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from rocketland.config import SimConfig, TierConfig
from rocketland.logging_utils import EpisodeLogger
from rocketland.sim import Outcome, RocketSim, State, Touchdown


@dataclass(frozen=True)
class Prediction:
    alt_m: float
    vz_mps: float
    confidence: float


@dataclass(frozen=True)
class PolicyInput:
    state: State
    turn: int
    wind_obs: float  # what the policy is told about the wind this turn
    cfg: SimConfig
    tier: TierConfig
    # Oracle world model: returns the true state after holding (throttle, gimbal) for one
    # interval, using a private copy of the sim. Only scripted baselines may use it.
    oracle: Callable[..., State]  # oracle(throttle, gimbal_deg, target_tilt_deg=None)
    history: tuple[TurnRecord, ...] = ()


@dataclass(frozen=True)
class PolicyOutput:
    throttle: float
    gimbal_deg: float  # ignored when target_tilt_deg is set
    prediction: Prediction | None = None
    reply: str | None = None
    format_ok: bool = True
    observation: str | None = None  # the text the policy was shown, for the replay log
    clamped_fields: tuple[str, ...] = ()  # fields the parser had to clamp
    reasoning: str | None = None  # separate thinking text, for models that return one
    target_tilt_deg: float | None = None  # set this to let the autopilot steer


class Policy(Protocol):
    def __call__(self, inp: PolicyInput) -> PolicyOutput: ...


@dataclass(frozen=True)
class TurnRecord:
    turn: int
    t: float  # sim time when the decision was made
    state: State
    wind_obs: float
    output: PolicyOutput
    result_state: State
    alt_err: float | None
    vz_err: float | None
    hit: bool | None
    clamped: bool
    applied_throttle: float
    applied_gimbal_deg: float


@dataclass
class EpisodeResult:
    tier: str
    seed: int
    outcome: Outcome
    touchdown: Touchdown | None
    turns: int
    fuel_start: float
    fuel_end: float
    turn_records: list[TurnRecord] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return self.outcome == Outcome.SUCCESS

    @property
    def n_clamps(self) -> int:
        return sum(r.clamped for r in self.turn_records)

    @property
    def format_error_rate(self) -> float:
        if not self.turn_records:
            return 0.0
        return sum(not r.output.format_ok for r in self.turn_records) / len(self.turn_records)


def _make_oracle(sim: RocketSim) -> Callable[..., State]:
    def oracle(
        throttle: float, gimbal_deg: float = 0.0, target_tilt_deg: float | None = None
    ) -> State:
        return sim.clone().step_interval(throttle, gimbal_deg, target_tilt_deg).state

    return oracle


def score_prediction(
    cfg: SimConfig, pred: Prediction | None, actual: State
) -> tuple[float | None, float | None, bool | None]:
    """Prediction error and hit flag. Missing predictions count as a miss (SPEC 5.3)."""
    if pred is None:
        return None, None, False
    alt_err = pred.alt_m - actual.z
    vz_err = pred.vz_mps - actual.vz
    hit = abs(alt_err) <= cfg.pred_tol_alt and abs(vz_err) <= cfg.pred_tol_vz
    return alt_err, vz_err, hit


class EpisodeStepper:
    """One episode, advanced one decision at a time.

    ``run_episode`` drives it with a Python policy. The Verifiers environment drives it
    with model replies. Both go through exactly this code.
    """

    def __init__(
        self,
        tier: TierConfig,
        seed: int,
        cfg: SimConfig | None = None,
        logger: EpisodeLogger | None = None,
        substeps: int = 1,
    ) -> None:
        self.cfg = cfg or SimConfig()
        self.tier = tier
        self.seed = seed
        self.sim = RocketSim(self.cfg, tier, seed, substeps)
        self.state = self.sim.state()
        self.records: list[TurnRecord] = []
        self.logger = logger
        self._wind_obs: float | None = None
        if logger is not None:
            logger.header(cfg=self.cfg, tier=tier, seed=seed, initial=self.sim.initial)
            logger.initial_state(self.state, wind=self.sim.wind.value)

    @property
    def done(self) -> bool:
        return self.sim.done

    def policy_input(self) -> PolicyInput:
        """What the policy sees this turn. Reads the wind sensor once per turn."""
        if self._wind_obs is None:
            self._wind_obs = self.sim.observe_wind()
        return PolicyInput(
            state=self.state,
            turn=self.sim.turn,
            wind_obs=self._wind_obs,
            cfg=self.cfg,
            tier=self.tier,
            oracle=_make_oracle(self.sim),
            history=tuple(self.records),
        )

    def apply(self, out: PolicyOutput) -> TurnRecord:
        inp_turn, state = self.sim.turn, self.state
        wind_obs = self.policy_input().wind_obs
        res = self.sim.step_interval(out.throttle, out.gimbal_deg, out.target_tilt_deg)
        alt_err, vz_err, hit = score_prediction(self.cfg, out.prediction, res.state)
        rec = TurnRecord(
            turn=inp_turn,
            t=state.t,
            state=state,
            wind_obs=wind_obs,
            output=out,
            result_state=res.state,
            alt_err=alt_err,
            vz_err=vz_err,
            hit=hit,
            clamped=res.action.clamped or bool(out.clamped_fields),
            applied_throttle=res.action.throttle,
            applied_gimbal_deg=res.action.gimbal_deg,
        )
        self.records.append(rec)
        if self.logger is not None:
            self.logger.steps(res.trace)
            self.logger.turn(rec, res.action)
        self.state = res.state
        self._wind_obs = None
        return rec

    def result(self) -> EpisodeResult:
        sim = self.sim
        assert sim.outcome is not None, "episode not finished"
        return EpisodeResult(
            tier=self.tier.name,
            seed=self.seed,
            outcome=sim.outcome,
            touchdown=sim.touchdown,
            turns=sim.turn,
            fuel_start=sim.initial.fuel,
            fuel_end=sim.fuel,
            turn_records=self.records,
        )

    def finish(self, reward: dict | None = None) -> EpisodeResult:
        result = self.result()
        if self.logger is not None:
            self.logger.result(result, reward=reward)
            self.logger.close()
        return result


def run_episode(
    policy: Policy,
    tier: TierConfig,
    seed: int,
    cfg: SimConfig | None = None,
    logger: EpisodeLogger | None = None,
    substeps: int = 1,
) -> EpisodeResult:
    stepper = EpisodeStepper(tier, seed, cfg=cfg, logger=logger, substeps=substeps)
    while not stepper.done:
        stepper.apply(policy(stepper.policy_input()))
    reward = None
    if logger is not None:
        from rocketland.reward import compute_reward  # local import, reward imports episode

        reward = compute_reward(stepper.result()).to_dict()
    return stepper.finish(reward=reward)
