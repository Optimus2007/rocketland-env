"""Single step RL tasks: one state, one reply, three rewards.

A full episode gives a model one reward at the very end, after 15 to 40 replies, so it is
hard to tell which reply helped. Here each training sample is a single moment of a flight.
The model reads the same prompt it would see in a real episode at that moment and writes
one reply. We grade that reply three ways and keep the parts separate:

    format      1 if the reply parses, else 0
    prediction  how close its predicted altitude and vertical speed are to where the sim
                really is 1 s later (after its own action), plus a Brier score on its
                confidence. The same per turn scores the episode reward uses.
    action      hold its action for 1 s, then let the scripted controller fly the rest of
                the flight. Score where that flight ends up. This judges an action by its
                consequence: an action that leaves the rocket in a spot nobody can save
                scores low even though the controller does the rest.

States come from flights of the scripted controller, the same flights with stretches of
random actions mixed in (to get falling fast, tilted and drifting states), and random
flights. Everything is rebuilt from (tier, seed, list of actions), because the sim is
deterministic, so a sample is a few hundred bytes and the reward is exact.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field

from baselines.pd_controller import PDController
from rocketland.config import TIERS, PromptConfig, RewardConfig, SimConfig
from rocketland.episode import EpisodeStepper, PolicyOutput, Prediction
from rocketland.parser import parse_action
from rocketland.sim import Outcome, State
from rocketland.text_interface import TextInterface

Action = tuple[float, float]  # (throttle, target tilt in degrees)


@dataclass
class StateSample:
    tier: str
    seed: int
    prefix: list[Action]  # actions already flown, one per turn
    kind: str  # which generator made it: pd, pd_perturbed, random
    tags: list[str] = field(default_factory=list)  # falling_fast, tilted, drifting, nominal
    messages: list[dict] = field(default_factory=list)  # prompt the model sees

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    @staticmethod
    def from_json(line: str) -> StateSample:
        d = json.loads(line)
        d["prefix"] = [tuple(a) for a in d["prefix"]]
        return StateSample(**d)


def naive_reply(s: State, throttle: float, tilt: float) -> str:
    """What the history shows for turns the data policy flew.

    The prediction is the "keeps its current speed" guess with confidence 0.5, so the
    history never hands the model good physics for free.
    """
    return json.dumps(
        {
            "predict": {"alt_m": round(s.z + s.vz, 1), "vz_mps": round(s.vz, 1), "confidence": 0.5},
            "throttle": round(throttle, 2),
            "tilt_deg": round(tilt, 1),
        }
    )


def tag_state(s: State) -> list[str]:
    """Rough labels for how much trouble the rocket is in."""
    tags = []
    # faster than a constant 6 m/s^2 braking from here could stop, with some slack
    if s.vz < -max(8.0, 1.15 * math.sqrt(2 * 6.0 * max(s.z, 0.0))):
        tags.append("falling_fast")
    if abs(math.degrees(s.theta)) > 8.0 or abs(math.degrees(s.omega)) > 10.0:
        tags.append("tilted")
    if abs(s.vx) > 4.0 or abs(s.x) > 40.0:
        tags.append("drifting")
    return tags or ["nominal"]


def replay(
    tier: str,
    seed: int,
    prefix: list[Action],
    cfg: SimConfig | None = None,
    prompt_cfg: PromptConfig | None = None,
) -> tuple[EpisodeStepper, TextInterface]:
    """Rebuild the stepper and the prompt history after ``prefix``."""
    cfg = cfg or SimConfig()
    stepper = EpisodeStepper(TIERS[tier], seed, cfg=cfg)
    iface = TextInterface(TIERS[tier], cfg, prompt_cfg or PromptConfig())
    for thr, tilt in prefix:
        inp = stepper.policy_input()
        obs = iface.observation(inp)
        out = iface.to_output(naive_reply(inp.state, thr, tilt), obs)
        rec = stepper.apply(out)
        iface.remember(rec)
    return stepper, iface


def _random_action(rng: random.Random, cfg: SimConfig) -> Action:
    lim = cfg.max_target_tilt_deg
    return (rng.uniform(0.0, 1.0), rng.uniform(-lim, lim))


def fly_for_states(
    tier: str, seed: int, kind: str, rng: random.Random, cfg: SimConfig | None = None
) -> list[list[Action]]:
    """Fly one data flight and return the action prefix of every turn it reached."""
    cfg = cfg or SimConfig()
    stepper = EpisodeStepper(TIERS[tier], seed, cfg=cfg)
    pd = PDController(tilt_mode=True)
    # pd_perturbed: one or two stretches of 1 to 4 random seconds
    noisy: set[int] = set()
    if kind == "pd_perturbed":
        for _ in range(rng.choice([1, 1, 2])):
            start = rng.randrange(0, max(1, TIERS[tier].max_turns - 5))
            noisy.update(range(start, start + rng.randint(1, 4)))
    prefixes: list[list[Action]] = []
    actions: list[Action] = []
    while not stepper.done:
        prefixes.append(list(actions))
        inp = stepper.policy_input()
        if kind == "random" or inp.turn in noisy:
            thr, tilt = _random_action(rng, cfg)
        else:
            out = pd(inp)
            thr, tilt = out.throttle, float(out.target_tilt_deg or 0.0)
        thr, tilt = round(thr, 2), round(tilt, 1)  # what a written reply can say
        stepper.apply(PolicyOutput(throttle=thr, gimbal_deg=0.0, target_tilt_deg=tilt))
        actions.append((thr, tilt))
    return prefixes


def build_dataset(
    n: int,
    seeds: list[int],
    tiers: tuple[str, ...] = ("easy", "medium"),
    mix: tuple[tuple[str, float], ...] = (("pd", 0.4), ("pd_perturbed", 0.45), ("random", 0.15)),
    seed: int = 0,
    max_random_turn: int = 6,
    prompt_version: str = "v1",
) -> list[StateSample]:
    """Sample ``n`` states. Each data flight contributes at most two states."""
    rng = random.Random(seed)
    cfg = SimConfig()
    kinds, weights = zip(*mix, strict=True)
    out: list[StateSample] = []
    seed_iter = iter(seeds)
    while len(out) < n:
        tier = rng.choice(tiers)
        ep_seed = next(seed_iter)
        kind = rng.choices(kinds, weights)[0]
        prefixes = fly_for_states(tier, ep_seed, kind, rng, cfg)
        if kind == "random":
            prefixes = prefixes[:max_random_turn]  # random flights are lost soon after
        if kind == "pd_perturbed":
            # prefer the seconds right after a random stretch, where the trouble is
            prefixes = prefixes[1:] or prefixes
        for prefix in rng.sample(prefixes, min(2, len(prefixes))):
            stepper, iface = replay(
                tier, ep_seed, prefix, cfg, PromptConfig(prompt_version=prompt_version)
            )
            if stepper.done:
                continue
            inp = stepper.policy_input()
            msgs = iface.messages(iface.observation(inp))
            out.append(
                StateSample(tier, ep_seed, prefix, kind, tag_state(inp.state), messages=msgs)
            )
            if len(out) >= n:
                break
    return out


# rewards


@dataclass(frozen=True)
class SingleStepReward:
    format: float
    prediction: float  # accuracy part, exp(-|alt err|/20) * exp(-|vz err|/4)
    calibration: float  # 1 - (confidence - hit)^2
    action: float
    # reported, not rewarded
    outcome: str  # how the flight ended after the controller took over
    hit: bool
    alt_err: float | None
    vz_err: float | None
    throttle: float
    tilt: float | None
    # skill versions, measured against the constant speed guess (alt + vz, same vz) for the
    # same second. Predicting "nothing changes" scores 0 here, however predictable the
    # rocket was made to be.
    prediction_skill: float = 0.0  # in [-1, 1], mean of the alt and vz skill
    skill_hit: bool = False  # within tolerance and closer than the guess on alt and vz
    calibration_skill: float = 0.0  # 1 - (confidence - skill_hit)^2
    naive_alt_err: float | None = None
    naive_vz_err: float | None = None

    def total(
        self, w_format: float, w_pred: float, w_cal: float, w_action: float, skill: bool = False
    ) -> float:
        pred = self.prediction_skill if skill else self.prediction
        cal = self.calibration_skill if skill else self.calibration
        return w_format * self.format + w_pred * pred + w_cal * cal + w_action * self.action


def action_score(stepper: EpisodeStepper, reward_cfg: RewardConfig | None = None) -> float:
    """Score where a finished flight ended, in [0, 1.1].

    1 for a landing plus up to 0.1 for fuel left, 0.3 * exp(-impact speed / 10) for a
    crash (the env's own landing score), 0 for flying away, tipping over or timing out.
    """
    rc = reward_cfg or RewardConfig()
    res = stepper.result()
    if res.outcome == Outcome.SUCCESS:
        return 1.0 + 0.1 * (res.fuel_end / res.fuel_start if res.fuel_start else 0.0)
    if res.outcome == Outcome.CRASH and res.touchdown is not None:
        return rc.crash_credit * math.exp(-res.touchdown.impact_speed / rc.crash_scale)
    return 0.0


SKILL_EPS_ALT = 0.5  # m, so a guess that is already right to the decimetre can't divide by ~0
SKILL_EPS_VZ = 0.1  # m/s


def skill(model_err: float, naive_err: float, eps: float) -> float:
    """How much closer than the constant speed guess, as a share of the guess's error."""
    v = (abs(naive_err) - abs(model_err)) / (abs(naive_err) + eps)
    return max(-1.0, min(1.0, v))


def score_reply(
    sample: StateSample,
    reply: str,
    cfg: SimConfig | None = None,
    takeover: bool = True,
    hold_s: int = 1,
) -> SingleStepReward:
    """Score one reply. The prediction is always checked against the state 1 s later. The
    action is held for ``hold_s`` seconds, then the scripted controller flies the rest."""
    cfg = cfg or SimConfig()
    stepper, iface = replay(sample.tier, sample.seed, sample.prefix, cfg)
    inp = stepper.policy_input()
    s0 = inp.state
    obs = iface.observation(inp)
    out = iface.to_output(reply, obs)
    rec = stepper.apply(out)
    s1 = stepper.state
    naive_alt_err = (s0.z + s0.vz * cfg.decision_interval) - s1.z
    naive_vz_err = s0.vz - s1.vz
    rc = RewardConfig()
    pred_score, cal_score, pred_skill, cal_skill, skill_hit = 0.0, 0.0, 0.0, 0.0, False
    if out.format_ok and rec.alt_err is not None and rec.vz_err is not None:
        pred_score = math.exp(-abs(rec.alt_err) / rc.pred_alt_scale) * math.exp(
            -abs(rec.vz_err) / rc.pred_vz_scale
        )
        assert out.prediction is not None
        cal_score = 1.0 - (out.prediction.confidence - (1.0 if rec.hit else 0.0)) ** 2
        pred_skill = 0.5 * (
            skill(rec.alt_err, naive_alt_err, SKILL_EPS_ALT)
            + skill(rec.vz_err, naive_vz_err, SKILL_EPS_VZ)
        )
        skill_hit = bool(
            rec.hit
            and abs(rec.alt_err) < abs(naive_alt_err)
            and abs(rec.vz_err) < abs(naive_vz_err)
        )
        cal_skill = 1.0 - (out.prediction.confidence - (1.0 if skill_hit else 0.0)) ** 2
    for _ in range(hold_s - 1):
        if stepper.done:
            break
        stepper.apply(out)
    if takeover:
        pd = PDController(tilt_mode=True)
        while not stepper.done:
            stepper.apply(pd(stepper.policy_input()))
    act = action_score(stepper) if stepper.done else 0.0
    return SingleStepReward(
        format=1.0 if out.format_ok else 0.0,
        prediction=pred_score,
        calibration=cal_score,
        action=act,
        outcome=stepper.sim.outcome.value if stepper.sim.outcome else "flying",
        hit=bool(rec.hit),
        alt_err=rec.alt_err,
        vz_err=rec.vz_err,
        throttle=rec.applied_throttle,
        tilt=out.target_tilt_deg,
        prediction_skill=pred_skill,
        skill_hit=skill_hit,
        calibration_skill=cal_skill,
        naive_alt_err=naive_alt_err,
        naive_vz_err=naive_vz_err,
    )


def pd_reply(sample: StateSample, confidence: float = 0.9) -> str:
    """The scripted controller's reply for this state, with its oracle prediction."""
    stepper, _ = replay(sample.tier, sample.seed, sample.prefix)
    pd = PDController(tilt_mode=True)
    out = pd(stepper.policy_input())
    pred = out.prediction or Prediction(0.0, 0.0, 0.0)
    return json.dumps(
        {
            "predict": {
                "alt_m": round(pred.alt_m, 1),
                "vz_mps": round(pred.vz_mps, 1),
                "confidence": confidence,
            },
            "throttle": round(out.throttle, 2),
            "tilt_deg": round(float(out.target_tilt_deg or 0.0), 1),
        }
    )


def reply_for(throttle: float, tilt: float, alt: float = 0.0, vz: float = 0.0) -> str:
    return json.dumps(
        {
            "predict": {"alt_m": alt, "vz_mps": vz, "confidence": 0.5},
            "throttle": throttle,
            "tilt_deg": tilt,
        }
    )


def main() -> None:
    import argparse
    from collections import Counter
    from pathlib import Path

    from rocketland.config import PROMPT_VERSIONS, TRAIN_SEEDS

    ap = argparse.ArgumentParser(description="build a single step state dataset")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prompt-version", choices=PROMPT_VERSIONS, default="v1")
    args = ap.parse_args()
    data = build_dataset(
        args.n, list(TRAIN_SEEDS), seed=args.seed, prompt_version=args.prompt_version
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(d.to_json() + "\n" for d in data))
    print(f"wrote {len(data)} states to {args.out}")
    print("kinds", dict(Counter(d.kind for d in data)))
    print("tiers", dict(Counter(d.tier for d in data)))
    print("tags", dict(Counter(t for d in data for t in d.tags)))


if __name__ == "__main__":
    main()


__all__ = [
    "SingleStepReward",
    "StateSample",
    "build_dataset",
    "parse_action",
    "pd_reply",
    "replay",
    "reply_for",
    "score_reply",
]
