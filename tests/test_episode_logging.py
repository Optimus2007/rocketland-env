import itertools
import math

from baselines.pd_controller import PDController
from baselines.random_policy import RandomPolicy
from rocketland.config import EASY, HARD
from rocketland.episode import PolicyInput, PolicyOutput, run_episode
from rocketland.logging_utils import EpisodeLogger, episode_path, read_episode
from rocketland.sim import Outcome


def test_replay_jsonl_structure(tmp_path):
    path = episode_path(tmp_path, "easy", 100_000)
    res = run_episode(PDController(), EASY, 100_000, logger=EpisodeLogger(path, model="pd"))
    assert path.exists()
    recs = read_episode(path)
    kinds = [r["type"] for r in recs]
    assert kinds[0] == "header" and kinds[-1] == "result"
    assert set(kinds[1:-1]) == {"step", "turn"}
    assert kinds.count("turn") == res.turns
    header = recs[0]
    assert header["tier"] == "easy" and header["seed"] == 100_000 and header["model"] == "pd"
    assert "sim" in header["config"] and "tier" in header["config"]
    for r in recs:
        if r["type"] == "step":
            for key in (
                "t",
                "x",
                "z",
                "theta",
                "vx",
                "vz",
                "throttle",
                "gimbal_deg",
                "fuel",
                "wind",
            ):
                assert key in r
        if r["type"] == "turn":
            for key in (
                "t",
                "observation",
                "reply",
                "action",
                "prediction",
                "pred_error",
                "hit",
                "format_ok",
            ):
                assert key in r
    steps = [r for r in recs if r["type"] == "step"]
    assert all(b["t"] >= a["t"] for a, b in itertools.pairwise(steps))
    assert recs[-1]["outcome"] == res.outcome.value
    assert steps[-1]["z"] == 0.0  # landed episode ends at the contact point


def test_episode_runner_is_deterministic():
    a = run_episode(PDController(), HARD, 100_050)
    b = run_episode(PDController(), HARD, 100_050)
    assert a.outcome == b.outcome and a.touchdown == b.touchdown and a.turns == b.turns


def test_oracle_prediction_matches_reality():
    res = run_episode(PDController(), HARD, 100_001)
    errs = [(t.alt_err, t.vz_err) for t in res.turn_records]
    assert all(abs(a) < 1e-9 and abs(v) < 1e-9 for a, v in errs)
    assert all(t.hit for t in res.turn_records)


def test_missing_prediction_counts_as_miss():
    def engine_off(inp: PolicyInput) -> PolicyOutput:
        return PolicyOutput(throttle=0.0, gimbal_deg=0.0)

    res = run_episode(engine_off, EASY, 100_000)
    assert res.outcome == Outcome.CRASH
    assert all(t.hit is False for t in res.turn_records)
    assert res.touchdown is not None and res.touchdown.impact_speed > 50


def test_random_policy_records_clamp_free_actions():
    res = run_episode(RandomPolicy(3), EASY, 100_003)
    assert res.n_clamps == 0  # uniform draws are always in range
    assert all(0.0 <= t.output.throttle <= 1.0 for t in res.turn_records)
    assert all(math.isfinite(t.output.gimbal_deg) for t in res.turn_records)
