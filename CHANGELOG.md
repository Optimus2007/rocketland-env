# Changelog

## 1.0.0 (2026-12-28)

First frozen release. New runs default to prompt v1 and score v1. Results from before this release used v0 of both and still reproduce with `--prompt-version v0 --score-version v0`.

**Added**

* Benchmark score v1 (`rocketland/score.py`): 0.875 to 1 for a landing depending on the fuel left, 0 for everything else. This is the number to report. Partial credit for soft crashes stays in the training reward only.
* Prediction diagnostic next to the score: hit rate, the constant speed guess on the same turns, the difference with a 95% CI, and ECE.
* No steering baseline (`baselines/no_steering.py`): a soft descent that ignores the pad. Its landing rate on the same seeds is in every v1 results file and the Hall of Hacks table.
* `scripts/no_steering_reference.py`: how often no steering lands the exact flights the README and `RESULTS.md` report on, and from the reverse curriculum's handovers.
* Hall of Hacks: eight scripted cheats (`baselines/cheats.py`), tests that they score nothing, and a table (`results/hall_of_hacks.md`).
* Prompt, score and config fingerprint in every results file the eval scripts write.
* `VALIDITY.md`, with a check of how much the physics step size matters (`scripts/dt_sensitivity.py`).
* `CITATION.cff` and a CI workflow that runs the tests.

**Changed**

* README and `RESULTS.md` now show the no steering landing rate next to every landing result for a trained or API model. All of them are below it: 79 of 100 on short against 4 for the copied pilot, 22 of 100 on easy and medium against 1 for R2. The original numbers are unchanged.
* Medium is the recommended headline tier, because no steering lands about 0% there.
* The results tables have a no steering column.
* Prompt v1: the reply format example uses placeholders. The v0 example was a real action (throttle 0.8, tilt -2) that the untrained Qwen3-1.7B and training run B copied every turn. It also states the benchmark score exactly, and that predictions are a diagnostic that doesn't count.
* The old episode reward is now called the training reward (experimental). Its formula and weights are the same.
* The Verifiers and OpenEnv packages take a `mode`. `eval`, the new default, returns the benchmark score as the reward. `train` returns the training reward as before, so **RL code that uses them now has to pass `mode="train"`**. Both modes log every component. They also take a `prompt_version`. Both now install the simulator from the `v1.0.0` tag.
* Default run names start with `v1_`, so new runs never overwrite the committed v0 files.
