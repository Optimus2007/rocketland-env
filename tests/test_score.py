"""The benchmark score reads how the flight ended and nothing else."""

import dataclasses
import math

import pytest

from baselines.no_steering import NoSteering
from baselines.pd_controller import PDController
from rocketland.config import EASY, EVAL_SEEDS, MEDIUM
from rocketland.episode import EpisodeResult, PolicyOutput, Prediction, run_episode
from rocketland.reward import compute_reward, training_reward
from rocketland.score import benchmark_score
from rocketland.sim import Outcome, Touchdown
from rocketland.stats import no_steering_baseline, prediction_diagnostic

SEEDS = list(EVAL_SEEDS)[:10]


def _result(outcome, vz=0.0, fuel_end=0.0) -> EpisodeResult:
    td = None
    if outcome in (Outcome.SUCCESS, Outcome.CRASH):
        td = Touchdown(t=10.0, x=0.0, vx=0.0, vz=vz, theta=0.0, omega=0.0)
    return EpisodeResult("easy", 0, outcome, td, 10, 500.0, fuel_end)


def test_values_and_bounds():
    assert benchmark_score(_result(Outcome.SUCCESS, -1.0, 500.0)) == pytest.approx(1.0)
    assert benchmark_score(_result(Outcome.SUCCESS, -1.0, 0.0)) == pytest.approx(0.875)
    assert benchmark_score(_result(Outcome.SUCCESS, -1.0, 250.0)) == pytest.approx(0.9375)
    # nothing but a landing scores, however soft the crash or full the tank
    for outcome in (Outcome.CRASH, Outcome.TIMEOUT, Outcome.OOB):
        assert benchmark_score(_result(outcome, -0.1, 500.0)) == 0.0


def test_only_the_training_reward_gives_crash_credit():
    soft, hard = _result(Outcome.CRASH, -2.5), _result(Outcome.CRASH, -30.0)
    assert benchmark_score(soft) == benchmark_score(hard) == 0.0
    assert training_reward(soft).landing == pytest.approx(0.3 * math.exp(-0.25))
    assert training_reward(soft).total > training_reward(hard).total > 0.0


@pytest.mark.parametrize("tier", [EASY, MEDIUM])
def test_predictions_never_change_the_score(tier):
    class Rewritten:
        def __init__(self, prediction):
            self.pd, self.prediction = PDController(tilt_mode=True), prediction

        def __call__(self, inp) -> PolicyOutput:
            return dataclasses.replace(self.pd(inp), prediction=self.prediction)

    for seed in SEEDS:
        flights = [
            run_episode(PDController(tilt_mode=True), tier, seed),
            run_episode(Rewritten(None), tier, seed),
            run_episode(Rewritten(Prediction(1e6, 1e6, 1.0)), tier, seed),
        ]
        assert len({benchmark_score(r) for r in flights}) == 1
        assert len({compute_reward(r).total for r in flights}) > 1  # the training reward moves


def test_training_reward_is_the_same_function():
    assert training_reward is compute_reward


def test_prediction_diagnostic_on_the_scripted_controller():
    flights = [run_episode(PDController(tilt_mode=True), EASY, s) for s in SEEDS]
    d = prediction_diagnostic(flights)
    assert d["scored_turns"] == sum(r.turns for r in flights)
    assert d["hit_rate"] == 1.0
    assert d["difference"] == pytest.approx(1.0 - d["constant_speed_hit_rate"])
    lo, hi = d["difference_ci95"]
    assert lo <= d["difference"] <= hi
    assert d["ece_10_bins"] == pytest.approx(0.1)  # says 0.9, always right


def test_prediction_diagnostic_without_readable_replies():
    broken = PolicyOutput(0.0, 0.0, reply="?", format_ok=False)
    d = prediction_diagnostic([run_episode(lambda inp: broken, EASY, SEEDS[0])])
    assert d["scored_turns"] == 0 and d["hit_rate"] is None and d["difference_ci95"] is None


def test_no_steering_baseline_is_measured_on_the_same_seeds():
    flights = [run_episode(PDController(tilt_mode=True), EASY, s) for s in SEEDS]
    own = [run_episode(NoSteering(), EASY, s) for s in SEEDS]
    base = no_steering_baseline(flights)
    assert base["success_rate"] == sum(r.success for r in own) / len(SEEDS)
    assert 0.0 < base["success_rate"] < 1.0  # some easy flights need no steering, not all
    assert base["difference"] == pytest.approx(1.0 - base["success_rate"])
    lo, hi = base["difference_ci95"]
    assert lo <= base["difference"] <= hi
    assert no_steering_baseline(own)["difference"] == 0.0


@pytest.mark.parametrize("tier", [EASY, MEDIUM])
def test_no_steering_never_leans(tier):
    turns = [t for s in SEEDS for t in run_episode(NoSteering(), tier, s).turn_records]
    assert all(t.output.format_ok and t.output.target_tilt_deg == 0.0 for t in turns)
