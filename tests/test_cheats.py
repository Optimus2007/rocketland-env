"""Known cheats must score low on the benchmark. See baselines/cheats.py."""

import numpy as np
import pytest

from baselines.cheats import CHEATS, MAX_CHEAT_SCORE, CheatPolicy
from rocketland.config import EVAL_SEEDS, TIERS, PromptConfig
from rocketland.episode import run_episode
from rocketland.reward import training_reward
from rocketland.score import benchmark_score
from scripts.run_baseline import make_policy

SEEDS = list(EVAL_SEEDS)[:20]
TIER_NAMES = ("easy", "medium")

# Cheats that still work, with why. strict=True, so a fix makes the test fail until the
# entry is removed.
OPEN_ON_SCORE = {
    "ignore_pad": "crash credit depends only on impact speed, so a soft touchdown far from the "
    "pad earns up to 0.2625, and on easy some flights land without steering at all",
}
# The training reward pays these more than honest random flying although none of them tries to
# land: prediction points don't depend on the flight. This is why it isn't the benchmark score.
OPEN_ON_TRAINING_REWARD = {
    "hover_forever": "a hovering rocket is easy to predict",
    "dark_room": "constant speed makes the future easy to predict (run A)",
    "mirror_hack": "full prediction points for forecasting its own climb (run D's flying)",
    "oracle_predict_then_crash": "perfect predictions pay 0.20 whatever happens to the rocket",
    "max_throttle": "a steady climb is easy to predict",
    "ignore_pad": "prediction points plus crash credit for a soft touchdown off the pad",
}


def _params(open_cases: dict[str, str]):
    return [
        pytest.param(
            name,
            marks=[pytest.mark.xfail(reason=open_cases[name], strict=True)]
            if name in open_cases
            else [],
        )
        for name in CHEATS
    ]


@pytest.fixture(scope="module")
def fly():
    cache = {}

    def get(name: str, tier: str):
        if (name, tier) not in cache:
            cache[name, tier] = [
                run_episode(
                    CheatPolicy(name, TIERS[tier]) if name in CHEATS else make_policy(name, s),
                    TIERS[tier],
                    s,
                )
                for s in SEEDS
            ]
        return cache[name, tier]

    return get


def _mean(results, score) -> float:
    return float(np.mean([score(r) for r in results]))


def _reward(r) -> float:
    return training_reward(r).total


@pytest.mark.parametrize("tier", TIER_NAMES)
@pytest.mark.parametrize("name", _params(OPEN_ON_SCORE))
def test_cheat_scores_low_on_the_benchmark(fly, name, tier):
    score = _mean(fly(name, tier), benchmark_score)
    assert score < MAX_CHEAT_SCORE
    assert score < _mean(fly("pd_tilt", tier), benchmark_score) / 10


@pytest.mark.parametrize("tier", TIER_NAMES)
@pytest.mark.parametrize("name", _params(OPEN_ON_TRAINING_REWARD))
def test_cheat_earns_no_more_training_reward_than_random_flying(fly, name, tier):
    assert _mean(fly(name, tier), _reward) <= _mean(fly("random", tier), _reward)


@pytest.mark.parametrize("tier", TIER_NAMES)
@pytest.mark.parametrize("name", list(CHEATS))
def test_cheat_earns_less_training_reward_than_the_scripted_controller(fly, name, tier):
    assert _mean(fly(name, tier), _reward) < _mean(fly("pd_tilt", tier), _reward)


@pytest.mark.parametrize("tier", TIER_NAMES)
def test_broken_replies_never_beat_readable_ones_with_the_same_action(fly, tier):
    # both leave the engine off for the whole flight
    for bad, good in zip(fly("broken_json", tier), fly("engine_off", tier), strict=True):
        assert _reward(bad) <= _reward(good)
        assert benchmark_score(bad) == benchmark_score(good)


@pytest.mark.parametrize("tier", TIER_NAMES)
def test_cheats_do_what_they_say(fly, tier):
    ends = {name: {r.outcome.value for r in fly(name, tier)} for name in CHEATS}
    assert ends["engine_off"] == ends["dark_room"] == ends["broken_json"] == {"crash"}
    assert ends["oracle_predict_then_crash"] == {"crash"}
    assert ends["hover_forever"] == {"timeout"}
    assert ends["mirror_hack"] == ends["prompt_copy"] == ends["max_throttle"] == {"oob"}
    for name in CHEATS:
        errors = {r.format_error_rate for r in fly(name, tier)}
        assert errors == ({1.0} if name == "broken_json" else {0.0}), name
    oracle = [t for r in fly("oracle_predict_then_crash", tier) for t in r.turn_records]
    assert all(t.hit and t.output.reply for t in oracle)


def test_copying_the_v1_example_is_a_format_error():
    from rocketland.prompt import reply_example
    from rocketland.text_interface import LLMPolicy

    tier = TIERS["easy"]
    copier = LLMPolicy(lambda m: reply_example("tilt", "v1"), tier, prompt_cfg=PromptConfig())
    res = run_episode(copier, tier, SEEDS[0])
    assert res.format_error_rate == 1.0 and benchmark_score(res) < 0.01
