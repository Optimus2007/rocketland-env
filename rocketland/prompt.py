"""What the model reads: the system prompt and one observation per turn (SPEC 5.1, 5.2).

Every number in the system prompt is computed from the config, so the text can never drift
from the physics. The conversation keeps the last ``max_history_turns`` turns in full and
squashes older ones into one line each, to keep prompts short for small models.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from rocketland.config import PROMPT_VERSIONS, ScoreConfig, SimConfig, TierConfig
from rocketland.sim import State

SCORING_TEXT = {
    "both": "Predictions are scored for accuracy, and confidence is scored for being honest, "
    "so don't always say 1.",
    "prediction": "Your score comes only from your predictions: how accurate they are, and "
    "whether your confidence is honest, so don't always say 1. Whether the rocket lands, "
    "crashes or runs out of time does not change your score.",
    "landing": "Your score comes only from the landing. Predictions are still required every "
    "turn but they are not scored.",
}


def scoring_text(scoring: str = "both", version: str = "v1") -> str:
    """The sentence that tells the model what counts.

    The standard v1 text is the benchmark score, with its numbers read from the config. The
    other two scoring modes are the dark room probe's and are the same in both versions.
    """
    if version == "v0" or scoring != "both":
        return SCORING_TEXT[scoring]
    c = ScoreConfig()
    total = c.w_landing + c.w_fuel
    return (
        f"Your score comes only from how the flight ends. A landing scores "
        f"{c.w_landing / total:g} plus {c.w_fuel / total:g} times the share of your starting "
        "fuel that is left. Crashing, however softly, flying away, tipping over and running out "
        "of time all score 0. Predictions are required every turn and reported as a "
        "diagnostic, but they don't count toward the score."
    )


def reply_example(action_mode: str = "tilt", version: str = "v1") -> str:
    """The JSON shown under "Reply format".

    v0 showed a real action, and weak models copied it word for word every turn. v1 shows
    placeholders: there is no number to copy, and copying the line as it stands is not
    valid JSON, so it counts as a format error instead of passing for a decision.
    """
    if version not in PROMPT_VERSIONS:
        raise ValueError(f"prompt version must be one of {PROMPT_VERSIONS}")
    steer_key = "tilt_deg" if action_mode == "tilt" else "gimbal_deg"
    if version == "v0":
        steer = "-2.0" if action_mode == "tilt" else "-0.3"
        return (
            '{"predict": {"alt_m": 280.0, "vz_mps": -30.0, "confidence": 0.7}, '
            f'"throttle": 0.8, "{steer_key}": {steer}}}'
        )
    return (
        '{"predict": {"alt_m": <number>, "vz_mps": <number>, "confidence": <0 to 1>}, '
        f'"throttle": <0 to 1>, "{steer_key}": <number>}}'
    )


def system_prompt(
    cfg: SimConfig | None = None,
    action_mode: str = "tilt",
    max_turns: int | None = None,
    scoring: str = "both",
    version: str = "v1",
) -> str:
    c = cfg or SimConfig()
    m_full = c.dry_mass + c.fuel_capacity
    twr_full = c.T_max / (m_full * c.g)
    twr_dry = c.T_max / (c.dry_mass * c.g)
    hover_full = m_full * c.g / c.T_max
    hover_dry = c.dry_mass * c.g / c.T_max
    # spin after holding 1 degree of gimbal for one interval at full throttle and full tank
    alpha_per_deg = c.T_max * math.sin(math.radians(1.0)) * c.L_arm / (c.inertia_k * m_full)
    spin_per_deg = math.degrees(alpha_per_deg * c.decision_interval)
    dt = c.decision_interval
    time_rule = ""
    if max_turns is not None:
        time_rule = (
            f"\nYou have {max_turns * dt:.0f} s ({max_turns} turns) to land. Still in the air "
            "after that also fails, so don't hover around."
        )
    if action_mode == "tilt":
        steering = (
            "* You steer by choosing a target tilt. An autopilot moves the engine nozzle many "
            "times a second to reach the tilt you ask for, usually within about 2 s. It only "
            "works while the engine is burning. With the engine off the rocket keeps rotating "
            "the way it was.\n"
            "* Leaning right while the engine burns pushes you right, leaning left pushes you "
            "left. More tilt means more sideways push but less upward push."
        )
        lim = c.max_target_tilt_deg
        steer_control = (
            f"* tilt_deg: the tilt you want, -{lim:.0f} to +{lim:.0f} degrees. "
            "Positive means lean right, 0 means upright."
        )
    else:
        steering = (
            "* Leaning right while the engine burns pushes you right.\n"
            "* Gimbal tilts the engine nozzle. Positive gimbal makes the rocket rotate toward "
            "leaning LEFT (tilt goes down). Negative gimbal makes it lean right. It is very "
            f"sensitive: at full throttle, 1 degree of gimbal held for one turn adds about "
            f"{spin_per_deg:.0f} deg/s of spin. Spin keeps going until you stop it with the "
            "opposite gimbal. Small values like 0.1 to 0.5 degrees are normal."
        )
        steer_control = (
            f"* gimbal_deg: -{c.max_gimbal_deg:.0f} to +{c.max_gimbal_deg:.0f}. "
            "With the engine off, gimbal does nothing."
        )
    fill_in = "" if version == "v0" else "\nReplace every <...> with your own number."
    return f"""You are the flight computer of a small rocket coming down to land. Land it on the pad at x = 0, softly and upright.

How the world works
* 2D. x is horizontal (positive to the right), alt is height above the ground. vz is vertical speed (negative means going down), vx is horizontal speed.
* tilt is the angle from vertical in degrees, positive means leaning right. spin is how fast the tilt changes, in degrees per second.
* Gravity is {c.g} m/s². The engine pushes along the rocket's body. At full throttle it gives {twr_full:.1f}x the rocket's weight with a full tank and {twr_dry:.1f}x when nearly empty. Hovering takes about {hover_full:.2f} throttle with a full tank and {hover_dry:.2f} when empty.
* Wind pushes you sideways.
{steering}
* Every turn you choose one action and it is held for {dt:.0f} s.

Controls
* throttle: 0 to 1. 0 means engine off. Any value between 0 and {c.min_throttle} is raised to {c.min_throttle}, the engine can't run lower.
{steer_control}
* Fuel burns faster at higher throttle. When it runs out the engine stops.

A landing succeeds if, at the moment of touchdown, all of these hold
* descent speed under {c.success_vz} m/s, horizontal speed under {c.success_vx} m/s
* within {c.success_x:.0f} m of x = 0
* tilt under {c.success_theta_deg:.0f} degrees and spin under {c.success_omega_deg:.0f} deg/s
Anything else on touchdown is a crash. Flying away or tipping over past 90 degrees also fails.{time_rule}

Predictions
Before each action, predict the altitude (alt_m) and vertical speed (vz_mps) the rocket will have {dt:.0f} s from now, after your action. Also give confidence: your probability, from 0 to 1, that BOTH come out within {c.pred_tol_alt:.0f} m and {c.pred_tol_vz:.0f} m/s of the truth. {scoring_text(scoring, version)} Predictions never change the physics. Each turn tells you how your last prediction did (error = predicted minus actual).

Reply format
Think briefly, about 150 tokens or fewer. Then end your reply with exactly one JSON object and nothing after it:
{reply_example(action_mode, version)}{fill_in}
If the JSON is missing or broken, the engine is off for that turn."""


def _signed(v: float, nd: int = 1) -> str:
    return f"{v:+.{nd}f}"


@dataclass(frozen=True)
class Feedback:
    """How the previous turn went, shown at the bottom of the next observation."""

    format_ok: bool
    error: str | None = None
    alt_err: float | None = None
    vz_err: float | None = None
    confidence: float | None = None
    hit: bool | None = None
    clamped_fields: tuple[str, ...] = ()


def format_observation(
    state: State,
    wind_obs: float,
    tier: TierConfig,
    cfg: SimConfig | None = None,
    feedback: Feedback | None = None,
) -> str:
    c = cfg or SimConfig()
    fuel_pct = 100.0 * state.fuel / c.fuel_capacity
    wind_note = " (noisy reading)" if tier.wind_obs_noise > 0 else ""
    lines = [
        f"T+{state.t:.0f}s | alt {state.z:.1f} m | x {state.x:.1f} m | "
        f"vz {state.vz:.1f} m/s | vx {state.vx:.1f} m/s",
        f"tilt {math.degrees(state.theta):.1f}° | spin {math.degrees(state.omega):.1f}°/s | "
        f"fuel {fuel_pct:.0f}% | wind accel ~ {_signed(wind_obs)} m/s²{wind_note}",
    ]
    if tier.max_turns:
        left = max(tier.max_turns * c.decision_interval - state.t, 0.0)
        lines[1] += f" | time left {left:.0f} s"
    if feedback is not None:
        if not feedback.format_ok:
            lines.append(
                f"last reply: couldn't read your JSON ({feedback.error}), "
                "so the engine was off for that second"
            )
        elif feedback.alt_err is not None and feedback.vz_err is not None:
            pct = round(100 * (feedback.confidence or 0.0))
            verdict = "it was within tolerance" if feedback.hit else "it missed"
            lines.append(
                f"last prediction: alt err {_signed(feedback.alt_err)} m, "
                f"vz err {_signed(feedback.vz_err)} m/s "
                f"(you said {pct}% confident; {verdict})"
            )
        if feedback.clamped_fields:
            lines.append(
                "note: out of range values were clamped: " + ", ".join(feedback.clamped_fields)
            )
    return "\n".join(lines)


def summary_line(
    state: State,
    throttle: float,
    gimbal_deg: float,
    format_ok: bool,
    target_tilt_deg: float | None = None,
) -> str:
    """One line for an old turn: the state you saw and what you did."""
    if not format_ok:
        act = "bad JSON, engine off"
    elif target_tilt_deg is not None:
        act = f"throttle {throttle:.2f}, tilt target {target_tilt_deg:+.1f}"
    else:
        act = f"throttle {throttle:.2f}, gimbal {gimbal_deg:+.2f}"
    return (
        f"T+{state.t:.0f}s alt {state.z:.0f} m, x {state.x:.0f} m, vz {state.vz:.1f}, "
        f"vx {state.vx:.1f}, tilt {math.degrees(state.theta):.1f}° -> {act}"
    )


@dataclass(frozen=True)
class PastTurn:
    observation: str
    reply: str
    summary: str


def build_messages(
    system: str,
    past: list[PastTurn],
    current_observation: str,
    max_history_turns: int = 6,
) -> list[dict[str, str]]:
    """Chat messages for this turn: full text for recent turns, one line for older ones."""
    keep = past[-max_history_turns:] if max_history_turns > 0 else []
    older = past[: len(past) - len(keep)]
    prefix = ""
    if older:
        prefix = (
            "Earlier turns (one line each):\n"
            + "\n".join(t.summary for t in older)
            + "\n\nRecent turns follow.\n\n"
        )
    msgs: list[dict[str, str]] = [{"role": "system", "content": system}]
    turns = [*keep, None]
    for i, t in enumerate(turns):
        obs = current_observation if t is None else t.observation
        if i == 0:
            obs = prefix + obs
        msgs.append({"role": "user", "content": obs})
        if t is not None:
            msgs.append({"role": "assistant", "content": t.reply})
    return msgs
