# State of the repo before RL training (8 Dec 2026)

## Layout

* `rocketland/`: the sim (`sim.py`), tiers and constants (`config.py`, `tiers.py`), the prompt and the strict JSON parser (`prompt.py`, `parser.py`), the episode runner (`episode.py`), the episode reward (`reward.py`), batched lockstep flights for local models (`batch.py`) and summary stats with bootstrap CIs (`stats.py`).
* `rocketland/single_step.py` (new): single step tasks for RL. A state dataset and the format, prediction, calibration and action rewards.
* `baselines/`: scripted controller (`pd_controller.py`), random policy, API evaluator.
* `train/`: the earlier multi turn GRPO (`grpo.py`), SFT warm start (`sft.py`), vLLM evaluator (`eval_local.py`), and the new single step GRPO (`grpo_single.py`).
* `kaggle/`: Kaggle job scripts. `analysis/`: tables, GIFs, viewer export. `viewer/`: the 3D replay site.

## Checks run today

* `uv run pytest -q -m "not slow"`: 101 passed, 3 skipped (openai, openenv and verifiers are not installed locally).
* Scripted controller (tilt mode), first 20 eval seeds: easy 20/20, medium 18/20, hard 10/20. About 4 ms per episode.
* Random policy, first 20 easy eval seeds: 0/20, all out of bounds.

## Numbers already in the repo (results/results_table.md)

| policy | tier | episodes | landed |
|---|---|---|---|
| scripted controller (tilt) | easy | 200 | 100% |
| scripted controller (tilt) | medium | 200 | 98.5% |
| scripted controller (tilt) | hard | 200 | 50.5% |
| random | each tier | 200 | 0% |
| Qwen3-1.7B, no training | short | 100 | 0% (all timeouts) |
| Qwen3-1.7B, copy scripted pilot (SFT) | short | 100 | 4% |
| Qwen3-1.7B, SFT then multi turn GRPO | short | 100 | 2% |
| gpt-oss-120b | easy | 15 | 0% (tipped over) |
| gemini-flash-lite-latest | easy | 20 | 0% (hovered until timeout) |
| gpt-oss-20b | easy | 20 | 0% (ran out of tokens, crashed) |

## What I measured about the new action reward before training

300 states (easy and medium, 46% of them in trouble: tilted, drifting or falling fast). For a fixed action held 1 s and then flown by the scripted controller, the mean action score was:

| action | 1 s hold | 3 s hold |
|---|---|---|
| scripted controller's own action | 0.95 | |
| throttle 0.8, tilt -2 (the prompt's example, what untrained Qwen copies) | 0.958 | 0.683 |
| throttle 0.5, tilt 0 | 0.961 | 0.785 |
| full throttle | 0.943 | 0.645 |
| engine off | 0.623 | 0.274 |
| throttle 0.7, tilt 15 | 0.641 | 0.386 |

Eight random actions on the same state have a spread (std) of 0.30, so the reward does separate actions. But with a 1 s hold the controller rescues almost anything sane, so copying the example scores as well as the controller. The main runs use the 1 s hold as specified. This is the biggest expected limitation.
