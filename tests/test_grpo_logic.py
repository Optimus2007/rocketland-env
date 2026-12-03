import json
import random

from rocketland.batch import run_batch
from rocketland.config import TIERS
from train.grpo import build_samples, group_advantages


def test_group_advantages_normalise_and_skip_flat_groups():
    a = group_advantages([0.0, 1.0, 0.5, 0.5])
    assert abs(sum(a)) < 1e-9 and a[1] > 0 > a[0]
    assert group_advantages([0.2, 0.2, 0.2]) is None


class FakeTokenizer:
    eos_token_id = 0

    def apply_chat_template(self, messages, **kw):
        return "|".join(m["content"] for m in messages)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [len(w) + 1 for w in text.split()]}


def _reply(throttle):
    return json.dumps(
        {
            "predict": {"alt_m": 100.0, "vz_mps": -5.0, "confidence": 0.5},
            "throttle": throttle,
            "tilt_deg": 0,
        }
    )


def test_samples_carry_the_flight_advantage():
    def gen(batch):
        # alternate two behaviours inside each group so rewards differ
        out = []
        for i, _ in enumerate(batch):
            out.append(_reply(0.0 if i % 2 else 0.45))
        return out

    runs = run_batch(gen, TIERS["short"], [1, 2], samples_per_seed=4)
    samples, kept = build_samples(runs, FakeTokenizer(), 4, 3, random.Random(0))
    assert kept >= 1
    assert all(s.completion_ids[-1] == 0 for s in samples)  # eos appended
    assert len(samples) <= kept * 4 * 3  # at most 3 turns per flight
    advs = {round(s.advantage, 6) for s in samples}
    assert any(a > 0 for a in advs) and any(a < 0 for a in advs)


def test_distinct_first_replies_flags_a_group_that_never_explores():
    from train.grpo import distinct_first_replies

    def same(batch):
        return [_reply(0.45) for _ in batch]

    runs = run_batch(same, TIERS["short"], [7], samples_per_seed=4)
    assert distinct_first_replies(runs) == 1.0

    def varied(batch):
        return [_reply(round(0.1 * i, 1)) for i, _ in enumerate(batch)]

    runs = run_batch(varied, TIERS["short"], [7], samples_per_seed=4)
    assert distinct_first_replies(runs) == 4.0
