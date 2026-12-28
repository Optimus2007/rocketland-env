"""What goes over the wire: the model's reply in, telemetry and chat messages out."""

from typing import Any

from openenv.core.env_server.types import Action, Observation, State
from pydantic import Field


class RocketAction(Action):
    """One turn: the model's full text reply. It must end with the JSON the prompt asks for."""

    reply: str = Field(..., description="The model's reply, ending in the action JSON")


class RocketObservation(Observation):
    """What the flight computer sees before its next reply."""

    text: str = Field(default="", description="This turn's telemetry as text")
    messages: list[dict[str, str]] = Field(
        default_factory=list,
        description="The chat to send to the model next: system prompt, recent turns, this turn",
    )
    tier: str = Field(default="easy")
    seed: int = Field(default=0)
    turn: int = Field(default=0)
    telemetry: dict[str, float] = Field(default_factory=dict, description="True state, SI units")
    last_turn: dict[str, Any] = Field(
        default_factory=dict,
        description="How the previous reply went: parsed ok, prediction errors, applied action",
    )
    outcome: str | None = Field(default=None, description="success, crash, timeout or oob")
    benchmark_score: float | None = Field(
        default=None,
        description="The number to report, set when the flight ends: landing and fuel only, 0 to 1",
    )
    no_steering_landed: bool | None = Field(
        default=None,
        description="Whether the no steering baseline lands this seed, set when the flight ends",
    )
    prediction_diagnostic: dict[str, float] = Field(
        default_factory=dict,
        description="Prediction hit rate and the constant speed guess's, never part of the score",
    )
    reward_breakdown: dict[str, float] = Field(
        default_factory=dict, description="Parts of the training reward (experimental)"
    )


class RocketState(State):
    tier: str = "easy"
    seed: int = 0
    done: bool = False
    outcome: str | None = None
