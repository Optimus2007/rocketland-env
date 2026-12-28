"""The OpenEnv wrapper flies the same episode as the core stepper and scores it the same."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("openenv")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "openenv_wrapper"))
from models import RocketAction
from server.rocketland_environment import RocketLandEnvironment

from baselines.no_steering import no_steering_lands
from baselines.pd_controller import PDController
from rocketland.config import TIERS, PromptConfig, RewardConfig, SimConfig
from rocketland.episode import EpisodeStepper
from rocketland.reward import compute_reward
from rocketland.text_interface import TextInterface
from train.sft import format_reply


def test_matches_core_episode():
    env = RocketLandEnvironment()
    obs = env.reset(seed=100003, tier="easy", mode="train")
    mirror = EpisodeStepper(TIERS["easy"], 100003, cfg=SimConfig())
    iface = TextInterface(TIERS["easy"], SimConfig(), PromptConfig())
    pd = PDController(tilt_mode=True)
    while not obs.done:
        inp = mirror.policy_input()
        text = iface.observation(inp)
        assert text == obs.text
        assert obs.messages == iface.messages(text)
        assert obs.reward == 0.0
        reply = format_reply(pd(inp), 0.8)
        iface.remember(mirror.apply(iface.to_output(reply, text)))
        obs = env.step(RocketAction(reply=reply))
    expected = compute_reward(mirror.result(), RewardConfig())
    assert obs.outcome == "success"
    assert obs.reward == pytest.approx(expected.total)
    assert env.state.done and env.state.step_count == mirror.sim.turn


def test_bad_reply_and_misuse():
    env = RocketLandEnvironment()
    with pytest.raises(RuntimeError):
        env.step(RocketAction(reply="{}"))
    env.reset(seed=1, tier="hard")
    obs = env.step(RocketAction(reply="no json"))
    assert obs.last_turn["format_ok"] is False and not obs.done
    with pytest.raises(ValueError):
        env.reset(tier="impossible")
    with pytest.raises(ValueError):
        env.reset(mode="score")


@pytest.mark.parametrize("kwargs", [{}, {"mode": "eval"}, {"mode": "train"}])
def test_mode_picks_the_reward_and_both_numbers_are_reported(kwargs):
    from rocketland.score import benchmark_score

    env = RocketLandEnvironment()
    obs = env.reset(seed=100003, tier="easy", **kwargs)
    mirror = EpisodeStepper(TIERS["easy"], 100003, cfg=SimConfig())
    iface = TextInterface(TIERS["easy"], SimConfig(), PromptConfig())
    pd = PDController(tilt_mode=True)
    while not obs.done:
        assert obs.benchmark_score is None
        reply = format_reply(pd(mirror.policy_input()), 0.8)
        mirror.apply(iface.to_output(reply, ""))
        obs = env.step(RocketAction(reply=reply))
    assert obs.benchmark_score == benchmark_score(mirror.result()) > 0.875
    training = compute_reward(mirror.result()).total
    assert obs.reward_breakdown["total"] == pytest.approx(training)
    assert obs.reward == (training if kwargs.get("mode") == "train" else obs.benchmark_score)
    assert obs.benchmark_score != pytest.approx(training)
    assert obs.no_steering_landed is no_steering_lands("easy", 100003)
    assert set(obs.prediction_diagnostic) == {"hit_rate", "constant_speed_hit_rate"}


def test_prompt_version_can_be_chosen():
    env = RocketLandEnvironment()
    v1 = env.reset(seed=1).messages[0]["content"]
    v0 = env.reset(seed=1, prompt_version="v0").messages[0]["content"]
    assert '"throttle": 0.8' in v0 and '"throttle": 0.8' not in v1
