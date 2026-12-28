"""Glue between the episode runner and a text model.

``TextInterface`` turns a ``PolicyInput`` into chat messages and a model reply into a
``PolicyOutput``. ``LLMPolicy`` wraps it around any ``complete(messages) -> str`` function,
so the same code serves the API evaluator, local models and the Verifiers environment.
"""

from __future__ import annotations

from collections.abc import Callable

from rocketland.config import PromptConfig, SimConfig, TierConfig
from rocketland.episode import PolicyInput, PolicyOutput, Prediction, TurnRecord
from rocketland.parser import parse_action
from rocketland.prompt import (
    Feedback,
    PastTurn,
    build_messages,
    format_observation,
    summary_line,
    system_prompt,
)

Messages = list[dict[str, str]]


class Reply(str):
    """Reply text that can also carry the model's separate reasoning, if it has one.

    Only the reply goes back into the conversation, like the providers do it. The
    reasoning is kept for the replay log and the viewer.
    """

    reasoning: str | None = None

    def __new__(cls, text: str, reasoning: str | None = None) -> Reply:
        obj = super().__new__(cls, text)
        obj.reasoning = reasoning
        return obj


def feedback_from(rec: TurnRecord, cfg: SimConfig, mode: str = "tilt") -> Feedback:
    out = rec.output
    if not out.format_ok:
        return Feedback(format_ok=False, error=parse_action(out.reply, cfg, mode).error)
    pred = out.prediction
    return Feedback(
        format_ok=True,
        alt_err=rec.alt_err,
        vz_err=rec.vz_err,
        confidence=pred.confidence if pred else None,
        hit=rec.hit,
        clamped_fields=out.clamped_fields,
    )


class TextInterface:
    def __init__(
        self,
        tier: TierConfig,
        cfg: SimConfig | None = None,
        prompt_cfg: PromptConfig | None = None,
    ) -> None:
        self.tier = tier
        self.cfg = cfg or SimConfig()
        self.prompt_cfg = prompt_cfg or PromptConfig()
        self.mode = self.prompt_cfg.action_mode
        self.system = system_prompt(
            self.cfg,
            self.mode,
            tier.max_turns,
            self.prompt_cfg.scoring,
            self.prompt_cfg.prompt_version,
        )
        self.past: list[PastTurn] = []

    def observation(self, inp: PolicyInput) -> str:
        fb = feedback_from(inp.history[-1], self.cfg, self.mode) if inp.history else None
        return format_observation(inp.state, inp.wind_obs, self.tier, self.cfg, fb)

    def messages(self, observation: str) -> Messages:
        return build_messages(
            self.system, self.past, observation, self.prompt_cfg.max_history_turns
        )

    def to_output(self, reply: str, observation: str) -> PolicyOutput:
        p = parse_action(reply, self.cfg, self.mode)
        pred = None
        if p.format_ok:
            assert p.alt_m is not None and p.vz_mps is not None and p.confidence is not None
            pred = Prediction(alt_m=p.alt_m, vz_mps=p.vz_mps, confidence=p.confidence)
        return PolicyOutput(
            throttle=p.throttle,
            gimbal_deg=p.gimbal_deg,
            prediction=pred,
            reply=reply,
            format_ok=p.format_ok,
            observation=observation,
            clamped_fields=p.clamped,
            reasoning=getattr(reply, "reasoning", None),
            target_tilt_deg=p.tilt_deg,
        )

    def remember(self, rec: TurnRecord) -> None:
        out = rec.output
        self.past.append(
            PastTurn(
                observation=out.observation or "",
                reply=str(out.reply or ""),
                summary=summary_line(
                    rec.state,
                    rec.applied_throttle,
                    rec.applied_gimbal_deg,
                    out.format_ok,
                    out.target_tilt_deg,
                ),
            )
        )


class LLMPolicy:
    """A policy backed by ``complete(messages) -> reply text``. One instance per episode."""

    def __init__(
        self,
        complete: Callable[[Messages], str],
        tier: TierConfig,
        cfg: SimConfig | None = None,
        prompt_cfg: PromptConfig | None = None,
    ) -> None:
        self.complete = complete
        self.iface = TextInterface(tier, cfg, prompt_cfg)
        self._seen = 0

    def __call__(self, inp: PolicyInput) -> PolicyOutput:
        for rec in inp.history[self._seen :]:
            self.iface.remember(rec)
        self._seen = len(inp.history)
        obs = self.iface.observation(inp)
        reply = self.complete(self.iface.messages(obs))
        return self.iface.to_output(reply, obs)
