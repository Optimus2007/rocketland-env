import json

from rocketland.single_step import (
    StateSample,
    build_dataset,
    pd_reply,
    replay,
    reply_for,
    score_reply,
)
from train.grpo_single import REWARD_SETS, group_advantages


def _data(n=20):
    return build_dataset(n, list(range(500, 2000)), seed=3)


def test_dataset_is_deterministic_and_round_trips():
    a, b = _data(), _data()
    assert [d.to_json() for d in a] == [d.to_json() for d in b]
    d = a[5]
    assert StateSample.from_json(d.to_json()) == d
    assert d.messages[0]["role"] == "system" and d.messages[-1]["role"] == "user"


def test_prompt_matches_replayed_state():
    d = _data()[7]
    stepper, iface = replay(d.tier, d.seed, d.prefix)
    assert not stepper.done
    assert iface.messages(iface.observation(stepper.policy_input())) == d.messages


def test_broken_reply_earns_nothing_but_still_flies():
    d = _data()[3]
    r = score_reply(d, "throttle 0.6 please")
    assert r.format == 0 and r.prediction == 0 and r.calibration == 0
    assert r.throttle == 0.0  # engine off for the turn, like the env
    assert r.outcome in {"success", "crash", "oob", "timeout"}


def test_scripted_reply_predicts_perfectly_and_lands():
    for d in _data(10):
        r = score_reply(d, pd_reply(d, confidence=1.0))
        assert r.format == 1
        assert r.hit and r.prediction > 0.95  # rounding to 0.1 only
        assert r.calibration == 1.0


def test_engine_off_scores_worse_than_scripted_on_average():
    data = _data(40)
    pd = sum(score_reply(d, pd_reply(d)).action for d in data)
    off = sum(score_reply(d, reply_for(0.0, 0.0)).action for d in data)
    assert pd > off


def test_reward_sets_and_advantages():
    assert REWARD_SETS["no_prediction"][1] == 0 and REWARD_SETS["no_prediction"][2] == 0
    assert REWARD_SETS["all"][3] == REWARD_SETS["no_prediction"][3]
    assert group_advantages([0.5, 0.5, 0.5], 0.1) is None
    adv = group_advantages([0.0, 0.01], 0.1)
    assert abs(adv[0]) < 0.06  # the floor keeps tiny gaps small
    adv = group_advantages([0.0, 1.0], 0.1)
    assert abs(adv[0] + 1) < 1e-9 and abs(adv[1] - 1) < 1e-9


def test_reply_json_is_valid():
    d = _data()[0]
    obj = json.loads(pd_reply(d))
    assert set(obj) == {"predict", "throttle", "tilt_deg"}


def _constant_speed_reply(d, throttle=0.35, confidence=0.9):
    stepper, _ = replay(d.tier, d.seed, d.prefix)
    s = stepper.policy_input().state
    return json.dumps(
        {
            "predict": {
                "alt_m": round(s.z + s.vz, 1),
                "vz_mps": round(s.vz, 1),
                "confidence": confidence,
            },
            "throttle": throttle,
            "tilt_deg": 0.0,
        }
    )


def test_constant_speed_guess_earns_no_skill_but_scripted_does():
    data = _data(12)
    naive = [score_reply(d, _constant_speed_reply(d)) for d in data]
    pd = [score_reply(d, pd_reply(d, confidence=1.0)) for d in data]
    # the guess is the baseline, so its skill is about zero (only the 0.1 rounding differs)
    assert all(abs(r.prediction_skill) < 0.35 for r in naive)
    assert sum(r.prediction_skill for r in pd) / len(pd) > 0.5
    # the old reward pays the guess a lot, the new one doesn't
    assert sum(r.prediction for r in naive) / len(naive) > 0.3
    assert sum(r.prediction_skill for r in naive) / len(naive) < 0.15


def test_skill_reward_set_uses_skill_parts():
    d = _data()[2]
    r = score_reply(d, pd_reply(d, confidence=1.0))
    w = REWARD_SETS["skill"]
    assert r.total(*w, skill=True) == (
        w[0] * r.format + w[1] * r.prediction_skill + w[2] * r.calibration_skill + w[3] * r.action
    )


def test_longer_hold_keeps_the_action_for_more_seconds():
    d = _data()[4]
    reply = _constant_speed_reply(d, throttle=0.0)
    one = score_reply(d, reply, hold_s=1)
    three = score_reply(d, reply, hold_s=3)
    assert one.prediction == three.prediction  # prediction is still checked after 1 s
    assert three.action <= one.action + 1e-9 or three.outcome != one.outcome


def test_batch_advantages_do_not_blow_up_tiny_groups():
    from train.grpo_single import batch_advantages

    small = [0.90, 0.901, 0.899, 0.90]
    big = [0.0, 1.0, 0.5, 0.2]
    out = batch_advantages([small, big, [0.3] * 4], std_floor=0.1)
    assert out[2] is None
    assert max(abs(a) for a in out[0]) < 0.01
    assert max(abs(a) for a in out[1]) > 0.5
    assert max(abs(a) for a in group_advantages(small, 0.001)) > 1.0
