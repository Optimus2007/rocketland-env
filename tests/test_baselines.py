"""M1 acceptance checks for the baselines (SPEC 14). Run the slow ones with: pytest -m slow"""

import pytest

from baselines.pd_controller import PDController
from baselines.random_policy import RandomPolicy
from rocketland.config import EVAL_SEEDS, TIERS
from rocketland.episode import run_episode

PD_TARGETS = {"short": 0.9, "easy": 0.90, "medium": 0.70, "hard": 0.40}


def _success_rate(make_policy, tier_name: str, seeds) -> float:
    tier = TIERS[tier_name]
    return sum(run_episode(make_policy(s), tier, s).success for s in seeds) / len(seeds)


@pytest.mark.parametrize("tier_name", list(TIERS))
def test_random_policy_basically_never_lands(tier_name):
    seeds = list(EVAL_SEEDS)[:50]
    assert _success_rate(RandomPolicy, tier_name, seeds) <= 0.02


def test_pd_quick_smoke():
    seeds = list(EVAL_SEEDS)[:10]
    assert _success_rate(lambda s: PDController(), "easy", seeds) >= 0.9


@pytest.mark.slow
@pytest.mark.parametrize("tier_name", list(TIERS))
def test_pd_meets_m1_targets_on_eval_seeds(tier_name):
    rate = _success_rate(lambda s: PDController(), tier_name, list(EVAL_SEEDS))
    assert rate >= PD_TARGETS[tier_name], f"{tier_name}: {rate:.1%}"
