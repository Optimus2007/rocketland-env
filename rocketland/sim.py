"""Planar powered descent simulator (SPEC section 4). Physics only, no LLM code.

Coordinates: x to the right, z up, ground at z = 0, pad centred at x = 0.
theta is the tilt from vertical, positive means leaning right.

Gimbal sign: a positive gimbal angle points the thrust further to the right (thrust
direction is theta + gimbal), and the torque it makes rotates the rocket toward negative
theta, i.e. it starts leaning left. So to lean right you command a negative gimbal.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from enum import StrEnum

from rocketland.config import SimConfig, TierConfig
from rocketland.tiers import InitialConditions, episode_streams, sample_initial
from rocketland.wind import OUWind


class Outcome(StrEnum):
    SUCCESS = "success"
    CRASH = "crash"
    TIMEOUT = "timeout"
    OOB = "oob"


@dataclass(frozen=True)
class State:
    x: float
    z: float
    vx: float
    vz: float
    theta: float  # rad
    omega: float  # rad/s
    fuel: float  # kg
    t: float  # s


@dataclass(frozen=True)
class TraceStep:
    """State at the end of one physics step plus what was applied during it."""

    t: float
    x: float
    z: float
    vx: float
    vz: float
    theta: float
    omega: float
    fuel: float
    throttle: float
    gimbal_deg: float
    wind: float


@dataclass(frozen=True)
class AppliedAction:
    requested_throttle: float
    requested_gimbal_deg: float
    throttle: float
    gimbal_deg: float
    throttle_clamped: bool  # outside [0, 1]
    throttle_snapped: bool  # raised to min_throttle
    gimbal_clamped: bool
    # set when the policy asked for a tilt and the autopilot steered
    target_tilt_deg: float | None = None
    requested_target_tilt_deg: float | None = None
    target_tilt_clamped: bool = False

    @property
    def clamped(self) -> bool:
        return self.throttle_clamped or self.gimbal_clamped or self.target_tilt_clamped


@dataclass(frozen=True)
class Touchdown:
    t: float
    x: float
    vx: float
    vz: float
    theta: float
    omega: float

    @property
    def impact_speed(self) -> float:
        return math.hypot(self.vx, self.vz)


@dataclass(frozen=True)
class StepResult:
    state: State
    done: bool
    outcome: Outcome | None
    touchdown: Touchdown | None
    action: AppliedAction
    trace: tuple[TraceStep, ...]
    turn: int  # number of completed decision intervals


def is_success(cfg: SimConfig, td: Touchdown) -> bool:
    """Success criteria at touchdown (SPEC 4.6). Every bound is strict."""
    return (
        abs(td.vz) < cfg.success_vz
        and abs(td.vx) < cfg.success_vx
        and abs(td.x) < cfg.success_x
        and abs(math.degrees(td.theta)) < cfg.success_theta_deg
        and abs(math.degrees(td.omega)) < cfg.success_omega_deg
    )


def clamp_action(
    cfg: SimConfig, throttle: float, gimbal_deg: float, target_tilt_deg: float | None = None
) -> AppliedAction:
    if not (math.isfinite(throttle) and math.isfinite(gimbal_deg)):
        raise ValueError(f"non finite action: throttle={throttle}, gimbal_deg={gimbal_deg}")
    tilt = None
    if target_tilt_deg is not None:
        if not math.isfinite(target_tilt_deg):
            raise ValueError(f"non finite target tilt: {target_tilt_deg}")
        tlim = cfg.max_target_tilt_deg
        tilt = min(max(target_tilt_deg, -tlim), tlim)
    thr = min(max(throttle, 0.0), 1.0)
    throttle_clamped = thr != throttle
    throttle_snapped = 0.0 < thr < cfg.min_throttle
    if throttle_snapped:
        thr = cfg.min_throttle
    lim = cfg.max_gimbal_deg
    gim = min(max(gimbal_deg, -lim), lim)
    return AppliedAction(
        requested_throttle=float(throttle),
        requested_gimbal_deg=float(gimbal_deg),
        throttle=float(thr),
        gimbal_deg=float(gim),
        throttle_clamped=throttle_clamped,
        throttle_snapped=throttle_snapped,
        gimbal_clamped=gim != gimbal_deg,
        target_tilt_deg=tilt,
        requested_target_tilt_deg=None if target_tilt_deg is None else float(target_tilt_deg),
        target_tilt_clamped=tilt is not None and tilt != target_tilt_deg,
    )


def autopilot_gimbal_deg(
    cfg: SimConfig, theta: float, omega: float, target_tilt_deg: float, throttle: float, fuel: float
) -> float:
    """Gimbal that drives tilt toward the target. Uses nominal mass and thrust only."""
    if throttle <= 0.0 or fuel <= 0.0:
        return 0.0
    err = math.radians(target_tilt_deg) - theta
    alpha_des = cfg.autopilot_kp * err - cfg.autopilot_kd * omega
    m = cfg.dry_mass + fuel
    thrust = throttle * cfg.T_max
    # alpha = -thrust * sin(gimbal) * L_arm / (inertia_k * m)
    s = -alpha_des * cfg.inertia_k * m / (thrust * cfg.L_arm)
    s = max(-1.0, min(1.0, s))
    lim = cfg.max_gimbal_deg
    return max(-lim, min(lim, math.degrees(math.asin(s))))


class RocketSim:
    """Deterministic given (cfg, tier, seed) and the action sequence.

    ``substeps`` splits every physics step into that many Euler steps. The autopilot, the
    wind and the replay trace stay on the ``cfg.dt`` grid, so only the integration error
    changes. It exists for the dt check in VALIDITY.md; the benchmark uses 1.
    """

    def __init__(self, cfg: SimConfig, tier: TierConfig, seed: int, substeps: int = 1) -> None:
        if substeps < 1:
            raise ValueError("substeps must be at least 1")
        self.substeps = substeps
        self.cfg = cfg
        self.tier = tier
        self.seed = seed
        self.reset()

    # setup

    def reset(self, initial: InitialConditions | None = None) -> State:
        """Start a new episode. ``initial`` overrides the seeded draw (used by tests)."""
        streams = episode_streams(self.seed)
        ic = (
            initial if initial is not None else sample_initial(self.cfg, self.tier, streams.initial)
        )
        self.initial = ic
        self._obs_rng = streams.observation
        self.wind = OUWind(ic.wind_mean, self.tier.wind_sigma, self.tier.wind_tau, streams.wind)
        self.dry_mass = ic.dry_mass  # true values, may differ from cfg on hard
        self.T_max = ic.T_max
        self.x, self.z = ic.x, ic.z
        self.vx, self.vz = ic.vx, ic.vz
        self.theta, self.omega = ic.theta, ic.omega
        self.fuel = ic.fuel
        self.t = 0.0
        self.turn = 0
        self.done = False
        self.outcome: Outcome | None = None
        self.touchdown: Touchdown | None = None
        return self.state()

    def state(self) -> State:
        return State(self.x, self.z, self.vx, self.vz, self.theta, self.omega, self.fuel, self.t)

    def clone(self) -> RocketSim:
        """Exact copy, random streams included. Stepping the copy never touches this sim."""
        return copy.deepcopy(self)

    def observe_wind(self) -> float:
        """Wind reading for the policy: exact, or noisy on tiers with ``wind_obs_noise``."""
        noise = self.tier.wind_obs_noise
        if noise == 0.0:
            return self.wind.value
        return self.wind.value + noise * float(self._obs_rng.standard_normal())

    @property
    def mass(self) -> float:
        return self.dry_mass + self.fuel

    # dynamics

    def step_interval(
        self, throttle: float, gimbal_deg: float = 0.0, target_tilt_deg: float | None = None
    ) -> StepResult:
        """Hold one action for ``decision_interval`` seconds of physics.

        With ``target_tilt_deg`` the gimbal argument is ignored and the autopilot picks the
        gimbal every physics step to steer toward that tilt.
        """
        if self.done:
            raise RuntimeError("episode is over, call reset()")
        act = clamp_action(self.cfg, throttle, gimbal_deg, target_tilt_deg)
        trace: list[TraceStep] = []
        for _ in range(self.cfg.steps_per_interval):
            wind_used = self.wind.value
            if act.target_tilt_deg is not None:
                step_gimbal = autopilot_gimbal_deg(
                    self.cfg, self.theta, self.omega, act.target_tilt_deg, act.throttle, self.fuel
                )
            else:
                step_gimbal = act.gimbal_deg
            gimbal_rad = math.radians(step_gimbal)
            for _ in range(self.substeps):
                self._physics_step(act.throttle, gimbal_rad, self.cfg.dt / self.substeps)
                if self.done:
                    break
            self.wind.step(self.cfg.dt)
            trace.append(
                TraceStep(
                    t=self.t,
                    x=self.x,
                    z=self.z,
                    vx=self.vx,
                    vz=self.vz,
                    theta=self.theta,
                    omega=self.omega,
                    fuel=self.fuel,
                    throttle=act.throttle,
                    gimbal_deg=step_gimbal,
                    wind=wind_used,
                )
            )
            if self.done:
                break
        self.turn += 1
        if not self.done and self.turn >= self.tier.max_turns:
            self.done = True
            self.outcome = Outcome.TIMEOUT
        return StepResult(
            state=self.state(),
            done=self.done,
            outcome=self.outcome,
            touchdown=self.touchdown,
            action=act,
            trace=tuple(trace),
            turn=self.turn,
        )

    def _physics_step(self, throttle: float, gimbal_rad: float, dt: float) -> None:
        c = self.cfg
        m = self.dry_mass + self.fuel

        thrust = throttle * self.T_max if self.fuel > 0.0 else 0.0
        burn = thrust / (c.Isp * c.g0) * dt
        if burn > self.fuel:
            # fuel runs out part way through the step, average the thrust over the step
            thrust *= self.fuel / burn
            burn = self.fuel

        phi = self.theta + gimbal_rad
        ax = thrust * math.sin(phi) / m + self.wind.value - c.drag_coeff * self.vx
        az = thrust * math.cos(phi) / m - c.g - c.drag_coeff * self.vz
        torque = -thrust * math.sin(gimbal_rad) * c.L_arm
        alpha = torque / (c.inertia_k * m) - c.ang_damping * self.omega

        prev = (self.t, self.x, self.z, self.vx, self.vz, self.theta, self.omega, self.fuel)

        self.fuel = max(0.0, self.fuel - burn)
        # semi implicit Euler: velocities first, then positions with the new velocities
        self.vx += ax * dt
        self.vz += az * dt
        self.omega += alpha * dt
        self.x += self.vx * dt
        self.z += self.vz * dt
        self.theta += self.omega * dt
        self.t += dt

        if self.z <= 0.0:
            self._touch_down(prev)
        elif (
            abs(self.x) > c.oob_x
            or self.z > c.oob_z
            or abs(math.degrees(self.theta)) > c.oob_theta_deg
        ):
            self.done = True
            self.outcome = Outcome.OOB

    def _touch_down(self, prev: tuple[float, ...]) -> None:
        """Interpolate back to the moment z crossed 0 so we report contact values."""
        t0, x0, z0, vx0, vz0, th0, om0, fuel0 = prev
        frac = z0 / (z0 - self.z) if z0 > self.z else 1.0
        frac = min(max(frac, 0.0), 1.0)

        def lerp(a: float, b: float) -> float:
            return a + frac * (b - a)

        self.t = lerp(t0, self.t)
        self.x = lerp(x0, self.x)
        self.vx = lerp(vx0, self.vx)
        self.vz = lerp(vz0, self.vz)
        self.theta = lerp(th0, self.theta)
        self.omega = lerp(om0, self.omega)
        self.fuel = lerp(fuel0, self.fuel)
        self.z = 0.0
        td = Touchdown(
            t=self.t, x=self.x, vx=self.vx, vz=self.vz, theta=self.theta, omega=self.omega
        )
        self.touchdown = td
        self.done = True
        self.outcome = Outcome.SUCCESS if is_success(self.cfg, td) else Outcome.CRASH
