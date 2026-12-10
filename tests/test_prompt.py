import math

from rocketland.config import EASY, HARD, SimConfig
from rocketland.prompt import Feedback, PastTurn, build_messages, format_observation, system_prompt
from rocketland.sim import State


def test_system_prompt_has_the_required_facts():
    cfg = SimConfig()
    for mode, steer in (("gimbal", "Positive gimbal"), ("tilt", '"tilt_deg"')):
        _check_prompt(system_prompt(cfg, mode), cfg, steer)
    assert "gimbal_deg" not in system_prompt(cfg, "tilt")
    assert "tilt_deg" not in system_prompt(cfg, "gimbal")
    assert "30 s (30 turns) to land" in system_prompt(cfg, "tilt", 30)


def _check_prompt(p, cfg, steer):
    for must in (
        "x = 0",
        "positive means leaning right",
        steer,
        str(cfg.min_throttle),
        "0 means engine off",
        "9.81",
        "under 2.0 m/s",
        "under 1.0 m/s",
        "within 10 m",
        "tilt under 5",
        "spin under 10",
        '"predict"',
        "confidence",
        "150 tokens",
        "nothing after it",
    ):
        assert must in p, must
    assert "—" not in p


def test_observation_format_and_feedback():
    s = State(
        x=-41.23,
        z=312.44,
        vx=4.31,
        vz=-38.06,
        theta=math.radians(2.1),
        omega=math.radians(0.4),
        fuel=305.0,
        t=12.0,
    )
    fb = Feedback(format_ok=True, alt_err=6.2, vz_err=-1.1, confidence=0.7, hit=True)
    obs = format_observation(s, 1.2, EASY, SimConfig(), fb)
    assert obs.splitlines()[0] == "T+12s | alt 312.4 m | x -41.2 m | vz -38.1 m/s | vx 4.3 m/s"
    assert "fuel 61%" in obs and "wind accel ~ +1.2 m/s²" in obs and "noisy" not in obs
    assert (
        "alt err +6.2 m, vz err -1.1 m/s (you said 70% confident; it was within tolerance)" in obs
    )
    assert "noisy" in format_observation(s, 1.2, HARD)
    bad = format_observation(
        s, 0.0, EASY, feedback=Feedback(format_ok=False, error="no JSON object found")
    )
    assert "couldn't read your JSON" in bad


def test_history_keeps_last_six_turns_in_full():
    past = [PastTurn(f"obs {i}", f"reply {i}", f"summary {i}") for i in range(10)]
    msgs = build_messages("SYS", past, "obs now", max_history_turns=6)
    assert msgs[0] == {"role": "system", "content": "SYS"}
    assert len(msgs) == 1 + 2 * 6 + 1
    first_user = msgs[1]["content"]
    assert all(f"summary {i}" in first_user for i in range(4))
    assert "summary 4" not in first_user and first_user.endswith("obs 4")
    assert msgs[-1] == {"role": "user", "content": "obs now"}
    assert [m["content"] for m in msgs if m["role"] == "assistant"] == [
        f"reply {i}" for i in range(4, 10)
    ]


def test_short_history_has_no_summary():
    msgs = build_messages("SYS", [PastTurn("o0", "r0", "s0")], "obs now")
    assert msgs[1]["content"] == "o0" and len(msgs) == 4


def test_scoring_modes_change_only_the_scoring_sentence():
    from rocketland.config import SCORING_MODES

    base = system_prompt(SimConfig(), "tilt", 30)
    assert base == system_prompt(SimConfig(), "tilt", 30, "both")
    assert "Predictions are scored for accuracy" in base
    for mode in SCORING_MODES:
        text = system_prompt(SimConfig(), "tilt", 30, mode)
        assert len(text.splitlines()) == len(base.splitlines())
    assert "does not change your score" in system_prompt(SimConfig(), "tilt", 30, "prediction")
    assert "not scored" in system_prompt(SimConfig(), "tilt", 30, "landing")
