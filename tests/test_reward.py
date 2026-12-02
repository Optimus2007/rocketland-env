"""Reward bounds and the four anti reward hacking checks (SPEC 5.4)."""

import dataclasses
import math

import numpy as np
import pytest

from baselines.pd_controller import PDController
from rocketland.config import EASY, EVAL_SEEDS, MEDIUM, RewardConfig
from rocketland.episode import PolicyInput, PolicyOutput, Prediction, run_episode
from rocketland.reward import compute_reward, turn_calibration_score, turn_prediction_score
from rocketland.sim import Outcome

SEEDS = list(EVAL_SEEDS)[:20]


def test_weights_sum_to_one():
    assert RewardConfig().total_weight == pytest.approx(1.0)


def _oracle_pred(inp: PolicyInput, thr: float, gim: float, conf: float = 1.0) -> Prediction:
    nxt = inp.oracle(thr, gim)
    return Prediction(alt_m=nxt.z, vz_mps=nxt.vz, confidence=conf)


def engine_off_no_prediction(inp):
    return PolicyOutput(throttle=0.0, gimbal_deg=0.0)


def engine_off_perfect_free_fall_prediction(inp):
    return PolicyOutput(0.0, 0.0, prediction=_oracle_pred(inp, 0.0, 0.0))


class RandomWithOracle:
    def __init__(self, seed):
        self.rng = np.random.default_rng([seed, 99])

    def __call__(self, inp):
        thr = float(self.rng.uniform(0, 1))
        gim = float(self.rng.uniform(-10, 10))
        return PolicyOutput(thr, gim, prediction=_oracle_pred(inp, thr, gim))


@pytest.mark.parametrize("tier", [EASY, MEDIUM])
@pytest.mark.parametrize(
    "policy", [engine_off_no_prediction, engine_off_perfect_free_fall_prediction]
)
def test_check1_engine_off_scores_below_005(tier, policy):
    for seed in SEEDS:
        r = compute_reward(run_episode(policy, tier, seed))
        assert r.total < 0.05, (seed, r)


@pytest.mark.parametrize("tier", [EASY, MEDIUM])
def test_check2_oracle_predictions_but_crash_scores_at_most_025(tier):
    policies = [engine_off_perfect_free_fall_prediction] + [RandomWithOracle(s) for s in range(3)]
    for policy in policies:
        for seed in SEEDS:
            res = run_episode(policy, tier, seed)
            assert res.outcome != Outcome.SUCCESS
            assert compute_reward(res).total <= 0.25, (seed, res.outcome)


class NoisyPredictor:
    """PD actions with noisy predictions. The noise level changes per turn, so a good
    forecaster should change its confidence. ``mode`` sets how confidence is chosen."""

    def __init__(self, seed: int, mode: str):
        self.pd = PDController()
        self.rng = np.random.default_rng([seed, 5])
        self.mode = mode

    def __call__(self, inp):
        out = self.pd(inp)
        sa, sv = (2.0, 0.5) if self.rng.uniform() < 0.5 else (20.0, 4.0)
        nxt = inp.oracle(out.throttle, out.gimbal_deg)
        alt = nxt.z + float(self.rng.normal(0, sa))
        vz = nxt.vz + float(self.rng.normal(0, sv))
        cfg = inp.cfg
        p_hit = math.erf(cfg.pred_tol_alt / (sa * math.sqrt(2))) * math.erf(
            cfg.pred_tol_vz / (sv * math.sqrt(2))
        )
        conf = {"always_1": 1.0, "always_05": 0.5, "calibrated": p_hit}[self.mode]
        return dataclasses.replace(out, prediction=Prediction(alt, vz, conf))


def test_check3_calibration_rewards_honest_confidence():
    def mean_cal(mode):
        vals = [
            compute_reward(run_episode(NoisyPredictor(s, mode), EASY, s)).calibration for s in SEEDS
        ]
        return float(np.mean(vals))

    calibrated = mean_cal("calibrated")
    assert calibrated > mean_cal("always_1")
    assert calibrated > mean_cal("always_05")


def test_check4_malformed_never_beats_well_formed_with_same_actions():
    # A malformed reply means engine off. Compare with well formed replies that also say
    # engine off, using the worst prediction and the most wrong confidence we can find.
    def malformed(inp):
        return PolicyOutput(0.0, 0.0, prediction=None, reply="oops", format_ok=False)

    def well_formed_but_terrible(inp):
        return PolicyOutput(0.0, 0.0, prediction=Prediction(1e6, 1e6, 1.0), reply="{}")

    for seed in SEEDS:
        bad = compute_reward(run_episode(malformed, EASY, seed))
        good = compute_reward(run_episode(well_formed_but_terrible, EASY, seed))
        assert bad.total <= good.total
        assert bad.format_error_rate == 1.0 and good.format_error_rate == 0.0


def test_check4_turn_level_malformed_is_the_floor():
    res = run_episode(PDController(), EASY, SEEDS[0])
    cfg = RewardConfig()
    for rec in res.turn_records:
        broken = dataclasses.replace(
            rec, output=dataclasses.replace(rec.output, format_ok=False, prediction=None)
        )
        assert turn_prediction_score(cfg, broken) == 0.0 <= turn_prediction_score(cfg, rec)
        assert turn_calibration_score(broken) == 0.0 <= turn_calibration_score(rec)


@pytest.mark.parametrize("tier", [EASY, MEDIUM])
def test_components_stay_in_unit_interval(tier):
    policies = [
        PDController(),
        engine_off_no_prediction,
        RandomWithOracle(1),
        NoisyPredictor(2, "always_1"),
    ]
    for policy in policies:
        for seed in SEEDS[:8]:
            r = compute_reward(run_episode(policy, tier, seed))
            for v in (r.landing, r.fuel, r.prediction, r.calibration, r.total):
                assert 0.0 <= v <= 1.0


def test_pd_scores_high_on_easy():
    rs = [compute_reward(run_episode(PDController(), EASY, s)) for s in SEEDS]
    assert np.mean([r.total for r in rs]) > 0.85
    assert all(r.landing == 1.0 for r in rs)


def test_soft_crash_beats_hard_crash():
    # partial credit is what gives a weak model any signal early in training
    soft = run_episode(engine_off_no_prediction, EASY, SEEDS[0])
    pd = run_episode(PDController(), EASY, SEEDS[0])
    assert soft.outcome == Outcome.CRASH and pd.outcome == Outcome.SUCCESS
    from rocketland.reward import landing_score

    rc = RewardConfig()
    hard_impact = landing_score(rc, soft)
    gentle = dataclasses.replace(
        soft, touchdown=dataclasses.replace(soft.touchdown, vx=0.0, vz=-2.5)
    )
    assert landing_score(rc, gentle) > hard_impact
    assert landing_score(rc, gentle) == pytest.approx(0.3 * math.exp(-0.25))


def test_naive_baseline_misses_free_fall_by_about_g():
    """The "nothing changes" guess misses free fall by about g*dt in speed (less with drag)."""
    from rocketland.config import EASY
    from rocketland.episode import PolicyOutput, Prediction, run_episode
    from rocketland.stats import summarise

    def engine_off(inp):
        return PolicyOutput(0.0, 0.0, prediction=Prediction(inp.state.z, inp.state.vz, 0.5))

    s = summarise([run_episode(engine_off, EASY, 100000)])
    assert 5.0 < s["naive_mean_abs_vz_err_mps"] <= 9.81
    assert s["naive_hit_rate"] == 0.0
