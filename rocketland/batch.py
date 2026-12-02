"""Run many episodes in lockstep, so a local model can answer all of them in one batch.

Each turn we collect the chat messages of every episode still flying, hand them to
``generate`` in one call (vLLM is much faster on a batch than one at a time), then step
every sim with its reply. The same loop serves evaluation and RL training: for training
we keep every turn's messages and reply, and the episode's reward.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from rocketland.config import PromptConfig, RewardConfig, SimConfig, TierConfig
from rocketland.episode import EpisodeResult, EpisodeStepper
from rocketland.logging_utils import EpisodeLogger, episode_path
from rocketland.reward import RewardBreakdown, compute_reward
from rocketland.text_interface import Messages, TextInterface

Generate = Callable[[list[Messages]], list[str]]


@dataclass
class TurnSample:
    messages: Messages  # what the model saw
    reply: str  # what it wrote


@dataclass
class EpisodeRun:
    seed: int
    sample: int  # index within a group of runs on the same seed
    result: EpisodeResult
    reward: RewardBreakdown
    turns: list[TurnSample] = field(default_factory=list)


@dataclass
class _Slot:
    seed: int
    sample: int
    stepper: EpisodeStepper
    iface: TextInterface
    observation: str
    turns: list[TurnSample]


def run_batch(
    generate: Generate,
    tier: TierConfig,
    seeds: list[int],
    samples_per_seed: int = 1,
    cfg: SimConfig | None = None,
    prompt_cfg: PromptConfig | None = None,
    reward_cfg: RewardConfig | None = None,
    run_dir: Path | None = None,
    model_name: str = "local",
) -> list[EpisodeRun]:
    """Fly ``samples_per_seed`` episodes for each seed, all in lockstep.

    Replays are written to ``run_dir/episodes`` when given. With several samples per
    seed the file name gets a ``_s<k>`` suffix.
    """
    cfg = cfg or SimConfig()
    prompt_cfg = prompt_cfg or PromptConfig()
    slots: list[_Slot] = []
    for seed in seeds:
        for k in range(samples_per_seed):
            logger = None
            if run_dir is not None:
                path = episode_path(run_dir, tier.name, seed)
                if samples_per_seed > 1:
                    path = path.with_name(f"{path.stem}_s{k}{path.suffix}")
                logger = EpisodeLogger(path, model=model_name)
            stepper = EpisodeStepper(tier, seed, cfg=cfg, logger=logger)
            iface = TextInterface(tier, cfg, prompt_cfg)
            obs = iface.observation(stepper.policy_input())
            slots.append(_Slot(seed, k, stepper, iface, obs, []))

    active = list(slots)
    while active:
        batch = [s.iface.messages(s.observation) for s in active]
        replies = generate(batch)
        if len(replies) != len(batch):
            raise ValueError(f"generate returned {len(replies)} replies for {len(batch)}")
        still = []
        for s, msgs, reply in zip(active, batch, replies, strict=True):
            s.turns.append(TurnSample(msgs, reply))
            rec = s.stepper.apply(s.iface.to_output(reply, s.observation))
            s.iface.remember(rec)
            if not s.stepper.done:
                s.observation = s.iface.observation(s.stepper.policy_input())
                still.append(s)
        active = still

    runs = []
    for s in slots:
        reward = compute_reward(s.stepper.result(), reward_cfg)
        result = s.stepper.finish(reward=reward.to_dict() if run_dir is not None else None)
        runs.append(EpisodeRun(s.seed, s.sample, result, reward, s.turns))
    return runs
