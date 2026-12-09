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
