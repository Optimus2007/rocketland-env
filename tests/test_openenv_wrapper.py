"""The OpenEnv wrapper flies the same episode as the core stepper and scores it the same."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("openenv")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "openenv_wrapper"))
from models import RocketAction
from server.rocketland_environment import RocketLandEnvironment

from baselines.pd_controller import PDController
from rocketland.config import TIERS, PromptConfig, RewardConfig, SimConfig
from rocketland.episode import EpisodeStepper
from rocketland.reward import compute_reward
from rocketland.text_interface import TextInterface
from train.sft import format_reply


def test_matches_core_episode():
    env = RocketLandEnvironment()
    obs = env.reset(seed=100003, tier="easy")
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
