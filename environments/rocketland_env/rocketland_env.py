"""RocketLand as a multi turn Verifiers environment.

Each dataset row is one seeded episode (tier + seed). Every model reply is parsed into an
action, the simulator advances one second, and the model gets the next observation. The
episode ends on touchdown, out of bounds or the tier's turn limit. The physics, parser,
prompt and reward all come from the ``rocketland`` package, the same code the baselines use.

``mode`` picks what ``reward`` is. "eval" (the default) is the benchmark score: landing and
fuel only, the number to report. "train" is the training reward (experimental), the weighted
sum of landing, fuel, prediction and calibration. Both modes log every component.
"""

from __future__ import annotations

from typing import Any

import verifiers as vf
from datasets import Dataset

from baselines.no_steering import no_steering_lands
from rocketland.config import EVAL_SEEDS, TIERS, TRAIN_SEEDS, PromptConfig, RewardConfig, SimConfig
from rocketland.episode import EpisodeStepper
from rocketland.reward import compute_reward
from rocketland.score import benchmark_score
from rocketland.sim import Outcome
from rocketland.stats import prediction_diagnostic
from rocketland.text_interface import TextInterface

_EPISODE = "rocketland_episode"
_REWARD = "rocketland_reward"
MODES = ("eval", "train")


def _message_text(msg: Any) -> str:
    content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", "")
    if isinstance(content, list):
        parts = []
        for p in content:
            text = p.get("text") if isinstance(p, dict) else getattr(p, "text", None)
            if text:
                parts.append(text)
        return "".join(parts)
    return content or ""


def _last_reply(state: Any) -> str:
    completion = state["trajectory"][-1]["completion"]
    if isinstance(completion, list):
        for msg in reversed(completion):
            role = msg.get("role") if isinstance(msg, dict) else getattr(msg, "role", None)
            if role == "assistant":
                return _message_text(msg)
        return _message_text(completion[-1]) if completion else ""
    return str(completion)


class _Episode:
    """Per rollout state, kept out of the serialisable part of ``state``."""

    def __init__(self, tier_name: str, seed: int, cfg: SimConfig, prompt_cfg: PromptConfig):
        tier = TIERS[tier_name]
        self.stepper = EpisodeStepper(tier, seed, cfg=cfg)
        self.iface = TextInterface(tier, cfg, prompt_cfg)
        self.observation = self.iface.observation(self.stepper.policy_input())


def _to_vf(messages: list[dict[str, str]]) -> vf.Messages:
    kinds = {"system": vf.SystemMessage, "user": vf.UserMessage, "assistant": vf.AssistantMessage}
    return [kinds[m["role"]](content=m["content"]) for m in messages]


def _result_text(stepper: EpisodeStepper) -> str:
    res = stepper.result()
    td = res.touchdown
    if td is None:
        return f"Episode over: {res.outcome.value}."
    return (
        f"Episode over: {res.outcome.value}. Touchdown at x {td.x:.1f} m, "
        f"vz {td.vz:.2f} m/s, vx {td.vx:.2f} m/s."
    )


class RocketLandEnv(vf.MultiTurnEnv):
    def __init__(
        self,
        sim_cfg: SimConfig,
        reward_cfg: RewardConfig,
        prompt_cfg: PromptConfig,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.sim_cfg = sim_cfg
        self.reward_cfg = reward_cfg
        self.prompt_cfg = prompt_cfg

    async def setup_state(self, state: vf.State) -> vf.State:
        info = state["info"]
        state[_EPISODE] = _Episode(info["tier"], int(info["seed"]), self.sim_cfg, self.prompt_cfg)
        return state

    async def get_prompt_messages(self, state: vf.State) -> vf.Messages:
        ep: _Episode = state[_EPISODE]
        if state["trajectory"]:
            reply = _last_reply(state)
            out = ep.iface.to_output(reply, ep.observation)
            rec = ep.stepper.apply(out)
            ep.iface.remember(rec)
            if ep.stepper.done:
                state["final_env_response"] = [vf.UserMessage(content=_result_text(ep.stepper))]
                return []
            ep.observation = ep.iface.observation(ep.stepper.policy_input())
        return _to_vf(ep.iface.messages(ep.observation))

    async def env_response(self, messages: vf.Messages, state: vf.State, **kwargs: Any):
        # Not used: get_prompt_messages builds every turn itself so it can squash old
        # turns (the conversation is not a straight concatenation).
        return []

    @vf.cleanup
    async def score_episode(self, state: vf.State) -> None:
        ep: _Episode | None = state.pop(_EPISODE, None)
        if ep is None:
            return
        stepper = ep.stepper
        if not stepper.done:
            # the rollout stopped early (token limit, error): treat it as a timeout
            stepper.sim.done = True
            stepper.sim.outcome = Outcome.TIMEOUT
        result = stepper.result()
        r = compute_reward(result, self.reward_cfg)
        d = prediction_diagnostic([result], self.sim_cfg, n_boot=1)
        state[_REWARD] = {
            **r.to_dict(),
            "training_reward": r.total,
            "benchmark_score": benchmark_score(result),
            "no_steering_success": no_steering_lands(result.tier, result.seed, self.sim_cfg),
            "prediction_hit_rate": d["hit_rate"] or 0.0,
            "constant_speed_hit_rate": d["constant_speed_hit_rate"] or 0.0,
            "outcome": result.outcome.value,
        }


def _component(name: str):
    def fn(state: vf.State, **kwargs: Any) -> float:
        return float(state.get(_REWARD, {}).get(name, 0.0))

    fn.__name__ = name
    return fn


def success(state: vf.State, **kwargs: Any) -> float:
    return 1.0 if state.get(_REWARD, {}).get("outcome") == "success" else 0.0


def _rows(tier: str, seeds: list[int], sim_cfg: SimConfig, prompt_cfg: PromptConfig) -> Dataset:
    rows = []
    for seed in seeds:
        ep = _Episode(tier, seed, sim_cfg, prompt_cfg)
        rows.append(
            {
                "question": ep.observation,
                "answer": "",
                "info": {"tier": tier, "seed": seed},
            }
        )
    return Dataset.from_list(rows)


def load_environment(
    tier: str = "easy",
    num_train_episodes: int = 1000,
    num_eval_episodes: int = 200,
    max_history_turns: int = 6,
    action_mode: str = "tilt",
    prompt_version: str = "v1",
    mode: str = "eval",
    **kwargs: Any,
) -> vf.Environment:
    """RocketLand: land a 2D rocket while predicting your own next state.

    Args:
        tier: "easy", "medium" or "hard".
        num_train_episodes: training rows, drawn from train seeds 0 to 9999.
        num_eval_episodes: eval rows, from the fixed eval seeds 100000 to 100199.
        max_history_turns: recent turns kept in full, older ones squashed to one line.
        action_mode: "tilt" (the model picks a target tilt and an autopilot steers) or
            "gimbal" (the model sets the engine gimbal directly, much harder).
        prompt_version: "v1", or "v0" for the prompt used before v1.0.
        mode: what ``reward`` is. "eval" for the benchmark score, "train" for the training
            reward (experimental).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if tier not in TIERS:
        raise ValueError(f"tier must be one of {list(TIERS)}")
    if not 1 <= num_eval_episodes <= len(EVAL_SEEDS):
        raise ValueError(f"num_eval_episodes must be between 1 and {len(EVAL_SEEDS)}")
    sim_cfg = SimConfig()
    reward_cfg = RewardConfig()
    prompt_cfg = PromptConfig(
        max_history_turns=max_history_turns,
        action_mode=action_mode,
        prompt_version=prompt_version,
    )
    tier_cfg = TIERS[tier]

    dataset = _rows(tier, list(TRAIN_SEEDS)[:num_train_episodes], sim_cfg, prompt_cfg)
    eval_dataset = _rows(tier, list(EVAL_SEEDS)[:num_eval_episodes], sim_cfg, prompt_cfg)

    parts = {
        "landing": reward_cfg.w_landing,
        "fuel": reward_cfg.w_fuel,
        "prediction": reward_cfg.w_prediction,
        "calibration": reward_cfg.w_calibration,
    }
    paid = parts if mode == "train" else {"benchmark_score": 1.0}
    rubric = vf.Rubric(funcs=[_component(k) for k in paid], weights=list(paid.values()))
    # everything that isn't part of the reward in this mode is still logged
    for name in ("benchmark_score", "training_reward", *parts):
        if name not in paid:
            rubric.add_metric(_component(name))
    rubric.add_metric(success)
    for name in (
        "no_steering_success",
        "prediction_hit_rate",
        "constant_speed_hit_rate",
        "format_error_rate",
        "n_clamps",
        "powered_turns",
    ):
        rubric.add_metric(_component(name))

    return RocketLandEnv(
        sim_cfg=sim_cfg,
        reward_cfg=reward_cfg,
        prompt_cfg=prompt_cfg,
        dataset=dataset,
        eval_dataset=eval_dataset,
        system_prompt=TextInterface(tier_cfg, sim_cfg, prompt_cfg).system,
        rubric=rubric,
        max_turns=tier_cfg.max_turns + 1,
        **kwargs,
    )
