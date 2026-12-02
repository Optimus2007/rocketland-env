import json

from rocketland.batch import run_batch
from rocketland.config import TIERS
from rocketland.episode import run_episode
from rocketland.logging_utils import read_episode
from rocketland.reward import compute_reward
from rocketland.text_interface import LLMPolicy

REPLY = json.dumps(
    {"predict": {"alt_m": 100.0, "vz_mps": -5.0, "confidence": 0.5}, "throttle": 0.5, "tilt_deg": 0}
)


def _constant(batch):
    return [REPLY for _ in batch]


def test_batch_matches_one_at_a_time():
    tier = TIERS["short"]
    seeds = [100000, 100001, 100002]
    runs = run_batch(_constant, tier, seeds)
    for run, seed in zip(runs, seeds, strict=True):
        solo = run_episode(LLMPolicy(lambda m: REPLY, tier), tier, seed)
        assert run.result.outcome == solo.outcome
        assert run.result.turns == solo.turns == len(run.turns)
        assert run.reward.total == compute_reward(solo).total


def test_batch_records_what_the_model_saw(tmp_path):
    tier = TIERS["short"]
    seen = []

    def gen(batch):
        seen.append(len(batch))
        return _constant(batch)

    runs = run_batch(gen, tier, [100000, 100001], samples_per_seed=2, run_dir=tmp_path)
    assert len(runs) == 4 and seen[0] == 4
    assert seen == sorted(seen, reverse=True)  # finished episodes leave the batch
    first = runs[0].turns[0].messages
    assert first[0]["role"] == "system" and "time left" in first[-1]["content"]
    files = sorted(p.name for p in (tmp_path / "episodes").glob("[a-z]*.jsonl"))
    assert files == [
        "short_100000_s0.jsonl",
        "short_100000_s1.jsonl",
        "short_100001_s0.jsonl",
        "short_100001_s1.jsonl",
    ]
    assert read_episode(tmp_path / "episodes" / files[0])[-1]["type"] == "result"
