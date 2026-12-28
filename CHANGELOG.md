# Changelog

## 1.0.0 (2026-12-28)

First frozen release. New runs default to prompt v1 and score v1. Results from before this release used v0 of both and still reproduce with `--prompt-version v0 --score-version v0`.

**Added**

* Benchmark score v1 (`rocketland/score.py`): landing and fuel only, 0 to 1. This is the number to report.
* Prediction diagnostic next to the score: hit rate, the constant speed guess on the same turns, the difference with a 95% CI, and ECE.
* Hall of Hacks: nine scripted cheats (`baselines/cheats.py`), tests that they score low, and a table (`results/hall_of_hacks.md`). One, `ignore_pad`, is still open.
* Prompt, score and config fingerprint in every results file the eval scripts write.
* `VALIDITY.md`, with a check of how much the physics step size matters (`scripts/dt_sensitivity.py`).
* `CITATION.cff` and a CI workflow that runs the tests.

**Changed**

* Prompt v1: the reply format example uses placeholders. The v0 example was a real action (throttle 0.8, tilt -2) that the untrained Qwen3-1.7B and training run B copied every turn.
* The old episode reward is now called the training reward (experimental). Its formula and weights are the same.
* The Verifiers and OpenEnv packages report `benchmark_score` next to the training reward and take a `prompt_version`. Both now install the simulator from the `v1.0.0` tag.
* Default run names start with `v1_`, so new runs never overwrite the committed v0 files.
