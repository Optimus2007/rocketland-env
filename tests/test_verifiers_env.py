"""Drive the Verifiers environment with a fake model that replies with the PD controller's
action as text. Checks the multi turn loop, the context window and that the rubric reward
matches rocketland.reward exactly. Skipped if the llm extra isn't installed."""

import asyncio
import json
import sys
import time
from pathlib import Path

import pytest

vf = pytest.importorskip("verifiers")
from verifiers.legacy.types import ClientConfig, Response, ResponseMessage  # noqa: E402

from baselines.pd_controller import PDController  # noqa: E402
from rocketland.config import EASY, EVAL_SEEDS  # noqa: E402
from rocketland.episode import run_episode  # noqa: E402
from rocketland.reward import compute_reward  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[1] / "environments" / "rocketland_env"))
import rocketland_env  # noqa: E402


def _fake_reply(state, broken_every: int = 0) -> str:
    ep = state["rocketland_episode"]
    pd = state.setdefault("_pd", PDController())
    o = pd(ep.stepper.policy_input())
    n = len(state["trajectory"])
    if broken_every and n % broken_every == broken_every - 1:
        return "uh, let me think {not json"
    body = {
        "predict": {"alt_m": o.prediction.alt_m, "vz_mps": o.prediction.vz_mps, "confidence": 0.9},
        "throttle": o.throttle,
        "gimbal_deg": o.gimbal_deg,
    }
    return "holding the profile.\n```json\n" + json.dumps(body) + "\n```"


def _rollout(env, row, broken_every=0):
    async def fake(self, state, prompt, **kw):
        return Response(
            id="fake",
            created=int(time.time()),
            model="fake",
            message=ResponseMessage(
                role="assistant",
                content=_fake_reply(state, broken_every),
                finish_reason="stop",
                is_truncated=False,
            ),
        )

    async def go():
        cls = type(env)
        orig = cls.get_model_response
        cls.get_model_response = fake
        try:
            client = ClientConfig(api_base_url="http://127.0.0.1:9/v1", api_key_var="UNUSED")
            st = await env.rollout(row, client=client, model="fake")
            await env.rubric.score_rollout(st)
            return st
        finally:
            cls.get_model_response = orig

    return asyncio.run(go())


@pytest.fixture(scope="module")
def env():
    return rocketland_env.load_environment(
        tier="easy", num_train_episodes=2, num_eval_episodes=3, action_mode="gimbal"
    )


def test_dataset_rows(env):
    assert len(env.eval_dataset) == 3
    row = env.eval_dataset[0]
    assert row["info"]["seed"] == EVAL_SEEDS[0] and row["info"]["tier"] == "easy"
    assert row["question"].startswith("T+0s | alt ")


def test_fake_pd_rollout_lands_and_reward_matches(env):
    row = env.eval_dataset[0]
    st = _rollout(env, row)
    assert st["rocketland_reward"]["outcome"] == "success"
    assert st["metrics"]["success"] == 1.0
    direct = compute_reward(run_episode(PDController(), EASY, row["info"]["seed"]))
    # predictions differ a little (text rounding of confidence), landing must not
    assert st["metrics"]["landing"] == direct.landing == 1.0
    total = (
        0.7 * st["metrics"]["landing"]
        + 0.1 * st["metrics"]["fuel"]
        + 0.15 * st["metrics"]["prediction"]
        + 0.05 * st["metrics"]["calibration"]
    )
    assert st["reward"] == pytest.approx(total)
    # context window: system + summary user + 6 full turn pairs + current observation
    assert len(st["trajectory"][-1]["prompt"]) == 1 + 2 * 6 + 1


def test_broken_replies_count_as_format_errors(env):
    st = _rollout(env, env.eval_dataset[1], broken_every=4)
    assert st["metrics"]["format_error_rate"] > 0.0


def test_benchmark_score_is_reported_next_to_the_training_reward(env):
    from rocketland.score import benchmark_score

    row = env.eval_dataset[0]
    m = _rollout(env, row)["metrics"]
    direct = run_episode(PDController(), EASY, row["info"]["seed"])
    assert m["benchmark_score"] == pytest.approx(benchmark_score(direct))
    assert m["prediction_hit_rate"] == 1.0 > m["constant_speed_hit_rate"]


def test_prompt_version_reaches_the_model():
    def system(**kw):
        env = rocketland_env.load_environment(num_train_episodes=1, num_eval_episodes=1, **kw)
        return env.system_prompt

    assert '"throttle": 0.8' in system(prompt_version="v0")
    assert '"throttle": 0.8' not in system()
