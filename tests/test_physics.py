import dataclasses
import math

import numpy as np
import pytest

from rocketland.config import EASY, HARD, MEDIUM, SimConfig
from rocketland.sim import Outcome, RocketSim, Touchdown, clamp_action, is_success
from rocketland.tiers import InitialConditions

NO_DRAG = SimConfig(drag_coeff=0.0, ang_damping=0.0)


def make_sim(cfg=NO_DRAG, tier=EASY, seed=0, **ic_overrides) -> RocketSim:
    ic = InitialConditions(
        x=0.0,
        z=500.0,
        vx=0.0,
        vz=0.0,
        theta=0.0,
        omega=0.0,
        fuel=cfg.fuel_capacity,
        wind_mean=0.0,
        dry_mass=cfg.dry_mass,
        T_max=cfg.T_max,
    )
    ic = dataclasses.replace(ic, **ic_overrides)
    sim = RocketSim(cfg, dataclasses.replace(tier, max_turns=1000), seed)
    sim.reset(initial=ic)
    return sim


def test_free_fall_matches_kinematics():
    z0, vz0 = 500.0, -20.0
    sim = make_sim(z=z0, vz=vz0)
    for _ in range(3):
        sim.step_interval(0.0, 0.0)
    t = sim.t
    expected = z0 + vz0 * t - 0.5 * NO_DRAG.g * t**2
    displacement = expected - z0
    assert t == pytest.approx(3.0)
    assert abs(sim.z - expected) <= 0.01 * abs(displacement)
    assert sim.vz == pytest.approx(vz0 - NO_DRAG.g * t, rel=1e-9)
    assert sim.fuel == NO_DRAG.fuel_capacity


def test_hover_keeps_vertical_speed_near_zero():
    sim = make_sim()
    hover = sim.mass * NO_DRAG.g / NO_DRAG.T_max
    assert hover >= NO_DRAG.min_throttle  # not snapped, so this really is the hover throttle
    sim.step_interval(hover, 0.0)
    # mass drops by about 6 kg over the second, so a tiny upward drift is expected
    assert abs(sim.vz) < 0.05
    assert abs(sim.z - 500.0) < 0.05


def test_rocket_can_hover_at_every_mass():
    cfg = SimConfig()
    for mass in (cfg.dry_mass, cfg.dry_mass + cfg.fuel_capacity):
        assert cfg.min_throttle * cfg.T_max <= mass * cfg.g <= cfg.T_max


@pytest.mark.parametrize("gimbal", [2.0, 5.0])
def test_positive_gimbal_rotates_toward_negative_tilt(gimbal):
    sim = make_sim()
    sim.step_interval(0.6, gimbal)
    assert sim.omega < 0.0
    assert sim.theta < 0.0
    sim2 = make_sim()
    sim2.step_interval(0.6, -gimbal)
    assert sim2.theta == pytest.approx(-sim.theta)


def test_tilt_right_pushes_right():
    sim = make_sim(theta=math.radians(5.0))
    # hold the tilt with zero gimbal, thrust points along the body, rocket moves right
    sim.step_interval(0.8, 0.0)
    assert sim.vx > 0.0


def test_fuel_never_increases_and_empty_tank_gives_no_thrust():
    sim = make_sim(fuel=20.0)
    last = sim.fuel
    for _ in range(5):
        res = sim.step_interval(1.0, 0.0)
        for step in res.trace:
            assert step.fuel <= last + 1e-12
            last = step.fuel
    assert sim.fuel == 0.0
    vz_before = sim.vz
    sim.step_interval(1.0, 3.0)
    assert sim.vz == pytest.approx(vz_before - NO_DRAG.g * 1.0, abs=1e-9)
    assert sim.omega == 0.0


def test_min_throttle_snap_and_clamping():
    cfg = SimConfig()
    a = clamp_action(cfg, 0.1, 0.0)
    assert a.throttle == cfg.min_throttle and a.throttle_snapped and not a.clamped
    a = clamp_action(cfg, 0.0, 0.0)
    assert a.throttle == 0.0 and not a.throttle_snapped
    a = clamp_action(cfg, 1.7, -25.0)
    assert a.throttle == 1.0 and a.gimbal_deg == -cfg.max_gimbal_deg
    assert a.throttle_clamped and a.gimbal_clamped and a.clamped
    a = clamp_action(cfg, -0.3, 4.0)
    assert a.throttle == 0.0 and a.throttle_clamped and not a.gimbal_clamped
    a = clamp_action(cfg, 0.55, 3.0)
    assert (a.throttle, a.gimbal_deg, a.clamped, a.throttle_snapped) == (0.55, 3.0, False, False)
    with pytest.raises(ValueError):
        clamp_action(cfg, float("nan"), 0.0)


@pytest.mark.parametrize("tier", [EASY, MEDIUM, HARD])
def test_same_seed_same_actions_is_bitwise_identical(tier):
    rng = np.random.default_rng(123)
    actions = [(float(rng.uniform()), float(rng.uniform(-10, 10))) for _ in range(tier.max_turns)]

    def run():
        sim = RocketSim(SimConfig(), tier, seed=100_007)
        out = []
        for thr, gim in actions:
            res = sim.step_interval(thr, gim)
            out.extend(dataclasses.astuple(s) for s in res.trace)
            if res.done:
                break
        return out

    assert run() == run()


def test_different_seeds_differ():
    a = RocketSim(SimConfig(), MEDIUM, seed=1).state()
    b = RocketSim(SimConfig(), MEDIUM, seed=2).state()
    assert a != b


def test_touchdown_reports_contact_velocity_not_after_penetration():
    z0, vz0 = 30.0, -10.0
    sim = make_sim(z=z0, vz=vz0)
    res = None
    while sim.done is False:
        res = sim.step_interval(0.0, 0.0)
    assert res is not None and res.touchdown is not None
    td = res.touchdown
    assert sim.z == 0.0
    # contact speed from energy conservation; semi implicit Euler is within one step of g*dt
    analytic = -math.sqrt(vz0**2 + 2 * NO_DRAG.g * z0)
    assert td.vz == pytest.approx(analytic, abs=NO_DRAG.g * NO_DRAG.dt)
    # the last logged step is the contact point, the one before is still above ground
    last, before = res.trace[-1], res.trace[-2]
    assert last.z == 0.0 and before.z > 0.0
    assert (last.t, last.vz) == (td.t, td.vz)
    # contact velocity sits between the previous step and the after penetration value
    after_penetration_vz = before.vz - NO_DRAG.g * NO_DRAG.dt
    assert after_penetration_vz < td.vz <= before.vz
    assert before.t < td.t < before.t + NO_DRAG.dt
    assert res.outcome == Outcome.CRASH


def test_touchdown_interpolation_exact_for_linear_motion():
    # with no gravity and no thrust, motion is linear, so the contact time is exact
    cfg = dataclasses.replace(NO_DRAG, g=0.0)
    sim = make_sim(cfg=cfg, z=1.03, vz=-1.0, vx=0.5)
    assert not sim.step_interval(0.0, 0.0).done
    res = sim.step_interval(0.0, 0.0)
    assert res.done
    assert res.touchdown.t == pytest.approx(1.03)
    assert res.touchdown.vz == pytest.approx(-1.0)
    assert res.touchdown.x == pytest.approx(0.5 * 1.03)
    assert res.outcome == Outcome.SUCCESS


def _td(**kw) -> Touchdown:
    base = dict(t=10.0, x=0.0, vx=0.0, vz=-0.5, theta=0.0, omega=0.0)
    base.update(kw)
    return Touchdown(**base)


@pytest.mark.parametrize(
    "field,limit,to_unit",
    [
        ("vz", 2.0, lambda v: v),
        ("vx", 1.0, lambda v: v),
        ("x", 10.0, lambda v: v),
        ("theta", 5.0, math.radians),
        ("omega", 10.0, math.radians),
    ],
)
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_success_thresholds(field, limit, to_unit, sign):
    cfg = SimConfig()
    eps = 1e-6
    assert is_success(cfg, _td(**{field: sign * to_unit(limit - eps)}))
    assert not is_success(cfg, _td(**{field: sign * to_unit(limit + eps)}))


def test_out_of_bounds_by_tilt():
    sim = make_sim(theta=math.radians(89.0), omega=math.radians(30.0))
    res = sim.step_interval(0.0, 0.0)
    assert res.done and res.outcome == Outcome.OOB


def test_out_of_bounds_by_x():
    sim = make_sim(x=995.0, vx=20.0)
    res = sim.step_interval(0.0, 0.0)
    assert res.outcome == Outcome.OOB


def test_timeout():
    sim = RocketSim(SimConfig(), dataclasses.replace(EASY, max_turns=2), seed=0)
    sim.reset(
        initial=InitialConditions(0, 500, 0, 0, 0, 0, 500, 0, 1000, 37000),
    )
    assert not sim.step_interval(0.45, 0.0).done
    res = sim.step_interval(0.45, 0.0)
    assert res.done and res.outcome == Outcome.TIMEOUT
    with pytest.raises(RuntimeError):
        sim.step_interval(0.5, 0.0)


def test_clone_is_independent():
    sim = RocketSim(SimConfig(), HARD, seed=100_003)
    copy = sim.clone()
    a = copy.step_interval(0.7, 1.0)
    assert sim.t == 0.0
    b = sim.step_interval(0.7, 1.0)
    assert a.state == b.state  # same streams, same future


def test_hard_wind_reading_is_noisy_but_does_not_change_physics():
    s1 = RocketSim(SimConfig(), HARD, seed=100_011)
    s2 = RocketSim(SimConfig(), HARD, seed=100_011)
    for _ in range(5):
        s1.observe_wind()  # only s1 reads the sensor
        assert s1.step_interval(0.6, 0.0).state == s2.step_interval(0.6, 0.0).state
    assert s1.observe_wind() != s1.wind.value


def test_tilt_autopilot_reaches_target_and_holds():
    from rocketland.config import EASY, SimConfig
    from rocketland.sim import RocketSim
    from rocketland.tiers import InitialConditions

    cfg = SimConfig()
    ic = InitialConditions(
        x=0.0,
        z=1500.0,
        vx=0.0,
        vz=0.0,
        theta=0.0,
        omega=0.0,
        fuel=cfg.fuel_capacity,
        wind_mean=0.0,
        dry_mass=cfg.dry_mass,
        T_max=cfg.T_max,
    )
    sim = RocketSim(cfg, EASY, seed=0)
    sim.reset(ic)
    for _ in range(3):
        sim.step_interval(0.45, target_tilt_deg=10.0)
    assert abs(math.degrees(sim.theta) - 10.0) < 1.0
    assert abs(math.degrees(sim.omega)) < 2.0
    # back to upright, also settles
    for _ in range(3):
        sim.step_interval(0.45, target_tilt_deg=0.0)
    assert abs(math.degrees(sim.theta)) < 1.0
    # overshoot stays small along the way
    sim.reset(ic)
    peak = 0.0
    for _ in range(4):
        res = sim.step_interval(0.45, target_tilt_deg=10.0)
        peak = max(peak, max(math.degrees(s.theta) for s in res.trace))
    assert peak < 12.0


def test_tilt_target_is_clamped_and_gimbal_logged():
    from rocketland.config import EASY, SimConfig
    from rocketland.sim import RocketSim

    cfg = SimConfig()
    sim = RocketSim(cfg, EASY, seed=1)
    res = sim.step_interval(0.6, target_tilt_deg=90.0)
    assert res.action.target_tilt_deg == cfg.max_target_tilt_deg
    assert res.action.clamped
    assert any(s.gimbal_deg != 0.0 for s in res.trace)


def test_substeps_refine_the_integration_and_keep_the_wind():
    def fly(substeps):
        sim = RocketSim(SimConfig(), HARD, seed=100_004, substeps=substeps)
        return [s for _ in range(5) for s in sim.step_interval(0.6, target_tilt_deg=3.0).trace]

    one, two, many = fly(1), fly(2), fly(64)
    assert [s.wind for s in one] == [s.wind for s in two] == [s.wind for s in many]
    assert [s.t for s in one] == pytest.approx([s.t for s in many])
    # semi implicit Euler is first order: off by about a * dt * t / 2 after t seconds
    bound = SimConfig().g * SimConfig().dt * one[-1].t / 2 * 1.1
    err_one, err_two = (abs(tr[-1].z - many[-1].z) for tr in (one, two))
    assert err_two == pytest.approx(err_one / 2, rel=0.1) and err_one < bound
    with pytest.raises(ValueError):
        RocketSim(SimConfig(), HARD, seed=1, substeps=0)
