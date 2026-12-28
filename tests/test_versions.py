"""v1 is frozen, and everything from before v1.0 can still be reproduced with v0."""

import hashlib
import json
import platform
import re
from pathlib import Path

import pytest

from rocketland.config import (
    ACTION_MODES,
    EVAL_SEEDS,
    REWARD_V0,
    SCORING_MODES,
    TIERS,
    PromptConfig,
    RewardConfig,
    ScoreConfig,
    SimConfig,
)
from rocketland.episode import run_episode
from rocketland.parser import parse_action
from rocketland.prompt import reply_example, system_prompt
from rocketland.stats import summarise
from rocketland.versions import config_fingerprint, config_record
from scripts.run_baseline import make_policy

ROOT = Path(__file__).resolve().parents[1]
MAX_TURNS = (None, 15, 30, 40, 50)
# sha256 over every variant of the prompt. V0 was taken from the code before v1 existed.
V0_SHA = "5c2b32ec3f715b1e4a394c0d4fabd2d326f3195331aaa5926a93f1116825465f"
V1_SHA = "23b461ff2d1b8d927fcfd3bdcee10e333200c4a410eb2e8961f520207ecc867b"


def _all_prompts(version: str) -> list[str]:
    return [
        system_prompt(SimConfig(), mode, turns, scoring, version)
        for mode in ACTION_MODES
        for turns in MAX_TURNS
        for scoring in SCORING_MODES
    ]


@pytest.mark.parametrize("version,sha", [("v0", V0_SHA), ("v1", V1_SHA)])
def test_prompts_are_frozen_byte_for_byte(version, sha):
    text = "\0".join(_all_prompts(version))
    assert hashlib.sha256(text.encode()).hexdigest() == sha


@pytest.mark.parametrize("mode", ACTION_MODES)
def test_v1_prompt_has_no_action_to_copy(mode):
    fields = "alt_m|vz_mps|confidence|throttle|tilt_deg|gimbal_deg"
    for text in (p for p in _all_prompts("v1") if f'"{_steer(mode)}"' in p):
        assert not re.search(rf'"(?:{fields})"\s*:\s*[-+.\d]', text)
        # nothing in the prompt is a usable reply, not the example and not the whole text
        assert not parse_action(text, mode=mode).format_ok
    example = reply_example(mode, "v1")
    assert example in system_prompt(SimConfig(), mode)
    assert not parse_action(example, mode=mode).format_ok
    assert parse_action(reply_example(mode, "v0"), mode=mode).format_ok  # what v0 allowed


def _steer(mode: str) -> str:
    return "tilt_deg" if mode == "tilt" else "gimbal_deg"


@pytest.mark.parametrize("mode", ACTION_MODES)
def test_v1_example_names_every_field_the_parser_asks_for(mode):
    error = parse_action('{"predict": {}}', mode=mode).error
    needed = [name.split(".")[-1] for name in error.split(": ")[1].split(", ")]
    assert len(needed) == 5
    example = reply_example(mode, "v1")
    assert all(f'"{name}": <' in example for name in needed)
    filled = re.sub(r"<[^>]*>", "0.5", example)
    assert parse_action(filled, mode=mode).format_ok


def test_defaults_are_v1_and_unknown_versions_fail():
    assert PromptConfig().prompt_version == "v1"
    assert system_prompt() == system_prompt(version="v1") != system_prompt(version="v0")
    with pytest.raises(ValueError):
        PromptConfig(prompt_version="v2")
    with pytest.raises(ValueError):
        system_prompt(version="v2")
    with pytest.raises(ValueError):
        summarise([], score_version="v2")


def test_reward_and_score_constants_are_frozen():
    r = RewardConfig()
    assert r == REWARD_V0
    assert (r.w_landing, r.w_fuel, r.w_prediction, r.w_calibration) == (0.70, 0.10, 0.15, 0.05)
    assert (r.crash_credit, r.crash_scale, r.pred_alt_scale, r.pred_vz_scale) == (0.3, 10, 20, 4)
    assert ScoreConfig() == ScoreConfig(w_landing=0.70, w_fuel=0.10)


def test_fingerprint_is_frozen_and_covers_every_input():
    # if this fails, the sim or a tier changed: results are no longer comparable with v1.0
    assert config_fingerprint() == "5ed9699ca91d"
    others = {
        config_fingerprint(),
        config_fingerprint("v0", "v1"),
        config_fingerprint("v1", "v0"),
        config_fingerprint(sim_cfg=SimConfig(dt=0.025)),
    }
    assert len(others) == 4
    assert config_record("v0", "v0")["config_fingerprint"] == config_fingerprint("v0", "v0")


def _assert_same(a, b, path=""):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            _assert_same(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _assert_same(x, y, f"{path}[{i}]")
    elif isinstance(a, float):
        assert b == pytest.approx(a, rel=1e-9, abs=1e-9), path
    else:
        assert a == b, path


@pytest.mark.parametrize("tier", ["short", "easy", "medium", "hard"])
def test_scripted_controller_under_v0_matches_the_committed_results(tier):
    committed = json.loads((ROOT / "results" / "m1_pd_tilt_eval.json").read_text())
    results = [run_episode(make_policy("pd_tilt", s), TIERS[tier], s) for s in EVAL_SEEDS]
    now = json.loads(json.dumps(summarise(results, score_version="v0")))
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        assert now == committed["tiers"][tier]  # bit for bit where the file was made
    # sin, cos and exp can differ in the last bit between math libraries
    _assert_same(committed["tiers"][tier], now)


def test_v1_summary_only_adds_to_the_v0_one():
    results = [run_episode(make_policy("pd_tilt", s), TIERS["easy"], s) for s in EVAL_SEEDS[:5]]
    v0, v1 = summarise(results, score_version="v0"), summarise(results)
    assert set(v1) - set(v0) == {
        "benchmark_score",
        "no_steering_baseline",
        "prediction_diagnostic",
    }
    assert {k: v1[k] for k in v0} == v0
