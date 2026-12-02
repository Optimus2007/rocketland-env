"""Scripted reference controller (the "PD controller" of SPEC section 7).

This is the ceiling for the benchmark, not the story. It only sees what an LLM would see:
the state, the wind reading and the nominal vehicle constants in SimConfig. It does not know
the hidden mass and thrust variation on the hard tier. Its predictions come from the oracle
(a copy of the true sim) with confidence 0.9, as the spec asks.

It is a cascade of simple loops, run once per 1 s decision:

Vertical
    Target descent speed as a function of altitude,
    vz_target = -max(v_floor, min(k_alt * z, sqrt(2 * a_brake * z))),
    so it slows down smoothly and never asks for more braking than the engine has.
    The throttle is set so vz reaches the target by the end of the second.

Lateral
    Position error -> target sideways speed (capped) -> target sideways acceleration ->
    target thrust angle, with the observed wind cancelled. The descent is also slowed when
    there is still a lot of sideways distance to cover, so we don't hit the ground first.

Attitude
    With the gimbal held for a full second, rotation is twitchy (about 18 deg/s of spin
    per degree of gimbal at full throttle), so a plain PD on tilt overshoots. We use the
    exact one second model of tilt and spin and pick the angular acceleration that would
    put the tilt on target with zero spin after two seconds (two step deadbeat).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from rocketland.episode import PolicyInput, PolicyOutput, Prediction


@dataclass(frozen=True)
class PDParams:
    # vertical profile
    k_alt: float = 0.35  # 1/s
    a_brake: float = 6.0  # m/s^2, deceleration the profile plans for
    v_floor: float = 1.0  # m/s, final descent speed
    # lateral cascade
    t_pos: float = 7.0  # s, position error -> sideways speed
    vx_max: float = 15.0  # m/s
    t_vel: float = 2.5  # s, sideways speed error -> acceleration
    vx_only_alt: float = 15.0  # m, below this small x errors are ignored, only vx matters
    vx_only_x: float = 6.0  # m, what counts as a small x error (pad radius is 10)
    lateral_slack: float = 3.0  # s, extra time kept for the sideways correction
    couple_min_alt: float = 30.0  # m, below this the descent is never slowed for sideways
    # thrust adaptation (learns the hidden mass/thrust variation from the last second)
    adapt_rate: float = 0.5
    adapt_range: tuple[float, float] = (0.75, 1.3)
    # wind: blend the (noisy on hard) reading with the wind measured from last second
    wind_trust_measured: float = 0.7
    # strong wind near the ground: lean the sideways speed into the wind so the drift we
    # cannot cancel (tilt is capped) ends near zero at touchdown
    wind_bias_alt: float = 40.0  # m
    wind_bias_max: float = 1.5  # m/s
    coast_min_alt: float = 30.0  # m, never cut the engine below this
    # tilt limits
    max_tilt_deg: float = 20.0
    final_tilt_deg: float = 4.5
    taper_top: float = 100.0  # m
    taper_bottom: float = 10.0  # m
    # attitude
    attitude_gain: float = 1.0
    # prediction
    confidence: float = 0.9


def _clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


class PDController:
    def __init__(self, params: PDParams | None = None, tilt_mode: bool = False) -> None:
        """``tilt_mode``: output a target tilt for the sim's autopilot instead of a gimbal."""
        self.p = params or PDParams()
        self.tilt_mode = tilt_mode
        self.thrust_scale = 1.0
        self.wind_measured: float | None = None

    def _tilt_limit(self, z: float) -> float:
        p = self.p
        if z <= p.taper_bottom:
            deg = p.final_tilt_deg
        elif z >= p.taper_top:
            deg = p.max_tilt_deg
        else:
            f = (z - p.taper_bottom) / (p.taper_top - p.taper_bottom)
            deg = p.final_tilt_deg + f * (p.max_tilt_deg - p.final_tilt_deg)
        return math.radians(deg)

    def _vz_target(self, z: float, x: float, vx: float) -> float:
        p = self.p
        z = max(z, 0.0)
        speed = min(p.k_alt * z, math.sqrt(2.0 * p.a_brake * z))
        # time the sideways correction still needs: cover x at up to vx_max, then settle
        t_lat = abs(x) / p.vx_max + abs(vx) / 2.0 + p.lateral_slack
        if z > p.couple_min_alt and (abs(x) > 3.0 or abs(vx) > 0.5):
            speed = min(speed, z / t_lat)
        return -max(p.v_floor, speed)

    def _attitude_accel(self, theta: float, omega: float, theta_des: float, c: float) -> float:
        """Angular acceleration to hold for 1 s, from the two step deadbeat solution."""
        T = 1.0
        if c > 1e-9:
            e = math.exp(-c * T)
            beta = (1.0 - e) / c
            gamma = (T - beta) / c
        else:
            e, beta, gamma = 1.0, T, 0.5 * T * T
        # x2 = A^2 x0 + A B a1 + B a2 with A = [[1, beta], [0, e]], B = [gamma, beta]
        r1 = theta_des - theta - beta * (1.0 + e) * omega
        r2 = -e * e * omega
        det = (gamma + beta * beta) * beta - gamma * e * beta
        return self.p.attitude_gain * (r1 * beta - gamma * r2) / det

    def _learn_from_last_second(self, inp: PolicyInput) -> None:
        """Compare what we commanded last second with what happened.

        Vertical: the ratio of achieved to commanded thrust acceleration estimates the
        hidden thrust/mass variation. Horizontal: whatever sideways acceleration thrust
        and drag don't explain is the wind.
        """
        if inp.turn == 0 or not inp.history:
            self.thrust_scale = 1.0
            self.wind_measured = None
            return
        cfg, rec = inp.cfg, inp.history[-1]
        s0, s1 = rec.state, rec.result_state
        dt = s1.t - s0.t
        if dt < 0.99 * cfg.decision_interval or s1.z <= 0.0:
            return
        m = cfg.dry_mass + 0.5 * (s0.fuel + s1.fuel)
        phi = 0.5 * (s0.theta + s1.theta) + math.radians(rec.applied_gimbal_deg)
        a_thr = rec.applied_throttle * cfg.T_max / m * self.thrust_scale
        drag = cfg.drag_coeff

        ax = (s1.vx - s0.vx) / dt
        self.wind_measured = ax - a_thr * math.sin(phi) + drag * 0.5 * (s0.vx + s1.vx)

        commanded = rec.applied_throttle * cfg.T_max / m * math.cos(phi)
        if commanded < 1.0:
            return
        achieved = (s1.vz - s0.vz) / dt + cfg.g + drag * 0.5 * (s0.vz + s1.vz)
        lo, hi = self.p.adapt_range
        ratio = _clip(achieved / commanded, lo, hi)
        self.thrust_scale += self.p.adapt_rate * (ratio - self.thrust_scale)

    def _wind_estimate(self, wind_obs: float) -> float:
        if self.wind_measured is None:
            return wind_obs
        w = self.p.wind_trust_measured
        return w * self.wind_measured + (1.0 - w) * wind_obs

    def __call__(self, inp: PolicyInput) -> PolicyOutput:
        p, cfg, s = self.p, inp.cfg, inp.state
        g, drag, dt_dec = cfg.g, cfg.drag_coeff, cfg.decision_interval
        self._learn_from_last_second(inp)
        m = cfg.dry_mass + s.fuel  # nominal, the hidden variation is unknown
        a_max = cfg.T_max / m * self.thrust_scale

        # vertical: reach the target descent speed by the end of this second
        vz_t = self._vz_target(s.z, s.x, s.vx)
        a_v = (vz_t - s.vz) / dt_dec + g + drag * s.vz

        # lateral: position -> speed -> acceleration -> thrust angle
        wind = self._wind_estimate(inp.wind_obs)
        vx_t = _clip(-s.x / p.t_pos, -p.vx_max, p.vx_max)
        if s.z < p.vx_only_alt and abs(s.x) < p.vx_only_x:
            vx_t = 0.0
        if s.z < p.wind_bias_alt:
            # the most sideways push we will have once the tilt is capped for landing
            a_counter = g * math.tan(math.radians(p.final_tilt_deg))
            excess = abs(wind) - a_counter
            if excess > 0.0:
                t_rem = s.z / max(-vz_t, 0.5)
                bias = min(excess * t_rem / 2.0, p.wind_bias_max)
                vx_t -= math.copysign(bias, wind)
        ax_des = (vx_t - s.vx) / p.t_vel - wind + drag * s.vx
        tilt_lim = self._tilt_limit(s.z)
        phi = _clip(math.atan2(ax_des, max(a_v, 2.0)), -tilt_lim, tilt_lim)

        throttle = a_v / (a_max * math.cos(phi))
        if throttle < cfg.min_throttle:
            # min throttle would slow us more than wanted: high up, drop for a second;
            # near the ground, keep the engine lit so attitude stays under control
            throttle = 0.0 if s.z > p.coast_min_alt else cfg.min_throttle
        throttle = min(throttle, 1.0)

        if self.tilt_mode:
            tilt_deg = math.degrees(phi)
            nxt = inp.oracle(throttle, 0.0, tilt_deg)
            return PolicyOutput(
                throttle=throttle,
                gimbal_deg=0.0,
                target_tilt_deg=tilt_deg,
                prediction=Prediction(alt_m=nxt.z, vz_mps=nxt.vz, confidence=p.confidence),
            )

        gimbal_deg = 0.0
        if throttle > 0.0:
            alpha = self._attitude_accel(s.theta, s.omega, phi, cfg.ang_damping)
            thrust = throttle * cfg.T_max * self.thrust_scale
            sin_g = _clip(-alpha * cfg.inertia_k * m / (thrust * cfg.L_arm), -1.0, 1.0)
            gimbal_deg = _clip(
                math.degrees(math.asin(sin_g)), -cfg.max_gimbal_deg, cfg.max_gimbal_deg
            )

        nxt = inp.oracle(throttle, gimbal_deg)
        return PolicyOutput(
            throttle=throttle,
            gimbal_deg=gimbal_deg,
            prediction=Prediction(alt_m=nxt.z, vz_mps=nxt.vz, confidence=p.confidence),
        )
