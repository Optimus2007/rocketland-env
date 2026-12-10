import pytest

from train.grpo_curriculum import LEVELS, CurriculumConfig, parse_levels, start_prefix


def test_parse_levels():
    assert parse_levels("5,6,7,8,0") == (5, 6, 7, 8, 0)
    assert parse_levels(CurriculumConfig().levels) == LEVELS
    with pytest.raises(ValueError):
        parse_levels("")


def test_start_prefix_leaves_k_model_turns():
    actions = [(0.5, 0.0)] * 20
    assert len(start_prefix(actions, 5)) == 15
    assert start_prefix(actions, 0) == []
    assert start_prefix(actions, 25) == []


def test_task_reward_ranks_soft_touchdown_above_hard_crash_and_timeout():
    import math

    from train.grpo_curriculum import TASK_REWARD, task_reward

    cfg = task_reward(0.6, 5.0)
    assert cfg.total_weight == pytest.approx(1.0)
    assert cfg.w_prediction == 0.0 and cfg.w_calibration == 0.0
    soft = cfg.crash_credit * math.exp(-3.5 / cfg.crash_scale)
    hard = cfg.crash_credit * math.exp(-12.8 / cfg.crash_scale)
    assert soft > 5 * hard > 0.0  # a timeout scores 0
    default = CurriculumConfig()
    assert (default.crash_credit, default.crash_scale) == (
        TASK_REWARD.crash_credit,
        TASK_REWARD.crash_scale,
    )
