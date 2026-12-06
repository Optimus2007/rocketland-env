"""Client for a running RocketLand server (local, Docker or the Hugging Face Space)."""

from typing import Any

from openenv.core import EnvClient
from openenv.core.client_types import StepResult

from .models import RocketAction, RocketObservation, RocketState


class RocketLandEnv(EnvClient[RocketAction, RocketObservation, RocketState]):
    """
    >>> env = RocketLandEnv(base_url="http://localhost:8000").sync()
    >>> with env:
    ...     result = env.reset(seed=100003, tier="easy")
    ...     while not result.done:
    ...         reply = my_model(result.observation.messages)
    ...         result = env.step(RocketAction(reply=reply))
    ...     print(result.observation.outcome, result.reward)
    """

    def _step_payload(self, action: RocketAction) -> dict[str, Any]:
        return {"reply": action.reply}

    def _parse_result(self, payload: dict[str, Any]) -> StepResult[RocketObservation]:
        obs = RocketObservation(
            **{
                **payload.get("observation", {}),
                "done": payload.get("done", False),
                "reward": payload.get("reward"),
            }
        )
        return StepResult(observation=obs, reward=payload.get("reward"), done=obs.done)

    def _parse_state(self, payload: dict[str, Any]) -> RocketState:
        return RocketState(**payload)
