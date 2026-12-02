import pytest

from rocketland.config import SimConfig
from rocketland.parser import parse_action

GOOD = '{"predict": {"alt_m": 280.0, "vz_mps": -30.0, "confidence": 0.7}, "throttle": 0.8, "gimbal_deg": -2.0}'


def test_valid_json():
    p = parse_action(GOOD)
    assert p.format_ok and p.error is None
    assert (p.throttle, p.gimbal_deg, p.alt_m, p.vz_mps, p.confidence) == (
        0.8,
        -2.0,
        280.0,
        -30.0,
        0.7,
    )
    assert p.clamped == ()


def test_json_inside_code_fence():
    p = parse_action(f"descending a bit fast, more throttle.\n```json\n{GOOD}\n```")
    assert p.format_ok and p.throttle == 0.8


def test_extra_text_before_and_after():
    p = parse_action(f"thinking... {GOOD} that's my call")
    assert p.format_ok and p.gimbal_deg == -2.0


def test_multiple_objects_last_wins():
    first = GOOD.replace('"throttle": 0.8', '"throttle": 0.2')
    p = parse_action(f"earlier idea {first}\nfinal: {GOOD}")
    assert p.format_ok and p.throttle == 0.8


def test_nested_braces_do_not_count_as_separate_objects():
    p = parse_action(GOOD)
    assert p.alt_m == 280.0


@pytest.mark.parametrize(
    "text",
    [
        "",
        "no json at all, just vibes",
        '{"predict": {"alt_m": 280.0, "vz_mps": -30.0, "confidence": 0.7}, "throttle": 0.8, "gimbal_deg": ',
        f'{GOOD}\nactually wait {{"throttle": 0.5, ',  # broken object after a good one
        "{'throttle': 0.5}",  # python dict, not JSON
    ],
)
def test_broken_or_missing_json_is_invalid_and_engine_off(text):
    p = parse_action(text)
    assert not p.format_ok
    assert p.throttle == 0.0 and p.gimbal_deg == 0.0
    assert p.alt_m is None and p.confidence is None
    assert p.error


@pytest.mark.parametrize(
    "text",
    [
        '{"throttle": 0.8, "gimbal_deg": -2.0}',
        '{"predict": {"alt_m": 280.0, "vz_mps": -30.0}, "throttle": 0.8, "gimbal_deg": -2.0}',
        '{"predict": {"alt_m": 280.0, "vz_mps": -30.0, "confidence": 0.7}, "gimbal_deg": -2.0}',
        '{"predict": {"alt_m": 280.0, "vz_mps": -30.0, "confidence": 0.7}, "throttle": 0.8}',
        '{"predict": 5, "throttle": 0.8, "gimbal_deg": -2.0}',
    ],
)
def test_missing_keys(text):
    assert not parse_action(text).format_ok


@pytest.mark.parametrize(
    "bad",
    ['"0.8"', "true", "null", "NaN", "Infinity", "[0.8]"],
)
def test_non_numeric_values(bad):
    text = GOOD.replace('"throttle": 0.8', f'"throttle": {bad}')
    assert not parse_action(text).format_ok


def test_out_of_range_values_are_clamped_and_recorded():
    cfg = SimConfig()
    text = '{"predict": {"alt_m": -5, "vz_mps": -30, "confidence": 1.4}, "throttle": 1.7, "gimbal_deg": -25}'
    p = parse_action(text, cfg)
    assert p.format_ok
    assert p.throttle == 1.0 and p.gimbal_deg == -cfg.max_gimbal_deg and p.confidence == 1.0
    assert set(p.clamped) == {"throttle", "gimbal_deg", "confidence"}
    assert p.alt_m == -5  # predictions are not clamped, a bad guess is just a bad guess


def test_integers_are_fine():
    p = parse_action(
        '{"predict": {"alt_m": 280, "vz_mps": -30, "confidence": 1}, "throttle": 1, "gimbal_deg": 0}'
    )
    assert p.format_ok and p.throttle == 1.0


def test_tilt_mode_needs_tilt_deg():
    good = (
        '{"predict": {"alt_m": 1, "vz_mps": 2, "confidence": 0.5}, "throttle": 0.5, "tilt_deg": 45}'
    )
    p = parse_action(good, mode="tilt")
    assert p.format_ok and p.tilt_deg == 30.0 and "tilt_deg" in p.clamped and p.gimbal_deg == 0.0
    gim = good.replace("tilt_deg", "gimbal_deg")
    assert not parse_action(gim, mode="tilt").format_ok
    assert parse_action(gim, mode="gimbal").format_ok
