# Results after RL (8 Dec 2026)

Short version: single step GRPO made Qwen3-1.7B a near perfect one second forecaster and a worse pilot. None of the three trained models (A, B, and A plus multi turn GRPO) landed a single flight out of 100 each. The run that was paid for predictions found a shortcut: it stopped steering and held a throttle that keeps its speed almost constant, so the "nothing changes" guess comes true. It then flies straight into the ground at about 35 m/s. The run without the prediction reward kept copying the example reply from the prompt and flew away like the untrained model.

Every number below comes from code that was run. The commands are at the bottom. Rates are cut, not rounded, to the digits shown, so nothing is rounded up.

## What was trained

* **Task (Stage 1).** One decision from a saved state. A state is rebuilt exactly from (tier, seed, actions so far), so a reply can be scored by actually flying it. 3,000 states from easy and medium (`python -m rocketland.single_step --n 3000 --seed 0`): 1,182 from scripted flights, 1,320 from scripted flights with random kicks, 498 from random flights. The first 128 of the shuffled set are held out and never trained on.
* **Rewards, each logged on its own.** Format (reply parses), prediction (how close the predicted altitude and vertical speed are to the sim's true state one second later, `exp(-|alt err|/scale) * exp(-|vz err|/scale)`), calibration (1 minus the Brier score of the stated confidence against hit or miss, where a hit is within 10 m and 2 m/s), and action (apply the action for 1 s, then the scripted controller flies the rest; 1 plus up to 0.1 for fuel on a landing, 0.3 * exp(-impact speed / 10) on a crash, 0 otherwise).
* **A: all rewards** with weights format 0.1, prediction 0.2, calibration 0.1, action 0.6.
* **B: no prediction reward**, weights format 0.1, prediction 0, calibration 0, action 0.6. Prediction and calibration are still logged for B so the two runs can be compared.
* **Same budget for both:** Qwen3-1.7B, LoRA rank 16, alpha 32, lr 2e-5, 8 states per step, 8 replies per state, temperature 1, one update per batch, no KL, 4.5 hours of wall clock each on one Modal L4 (`train/grpo_single.py`). A reached step 312 and B step 304 when the time ran out. Median step time was 52.1 s for A and 52.3 s for B.

![reward curves](results/rl/reward_curves.png)

## Stage 1: the held out single step checks

These are the 128 held out states, scored exactly like training.

| run | held out check at step | action reward | landed after takeover | prediction hit rate | mean altitude error (m) | calibration (1 minus Brier) | mean throttle |
|---|---|---|---|---|---|---|---|
| A: all rewards | 0 | 0.949 | 86.7% | 29.3% | 11.66 | 0.710 | 0.417 |
| A: all rewards | 175 | 0.986 | 90.6% | 96.8% | 0.94 | 0.779 | 0.353 |
| A: all rewards | 312 | 0.981 | 89.8% | 98.4% | 0.88 | 0.962 | 0.347 |
| B: no prediction reward | 0 | 0.949 | 86.7% | 29.3% | 11.66 | 0.710 | 0.417 |
| B: no prediction reward | 175 | 0.974 | 89.8% | 27.3% | 12.12 | 0.697 | 0.439 |
| B: no prediction reward | 304 | 0.968 | 89.0% | 29.6% | 12.46 | 0.711 | 0.419 |

On this test A looks like a big success. Its prediction hit rate went from 29.3% to 98.4% and its altitude error from 11.66 m to 0.88 m. The action reward barely moved for either run (0.949 to 0.981 for A, to 0.968 for B), because with the scripted controller taking over after one second most actions end in a landing anyway. That was the main risk written down before training (see `docs/rl/state_before_training.md`), and it is what happened.

## Stage 2: full flights

Each pilot flew the same 50 easy and 50 medium held out seeds (100000 to 100049) at temperature 0.7, with no scripted takeover. The scripted controller and random baselines use the same seeds.

![how each flight ended](results/rl/landing_rates.png)

### How each flight ended (rate, 95% bootstrap CI over flights)

**easy**

| pilot | flights | landed | crashed | tipped over | flew away | out of time |
|---|---|---|---|---|---|---|
| scripted controller | 50 | 100.0% (100.0% to 100.0%) | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) |
| random actions | 50 | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) | 100.0% (100.0% to 100.0%) | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) |
| Qwen3-1.7B untrained | 50 | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) | 100.0% (100.0% to 100.0%) | 0.0% (0.0% to 0.0%) |
| A: GRPO all rewards | 50 | 0.0% (0.0% to 0.0%) | 100.0% (100.0% to 100.0%) | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) |
| B: GRPO no prediction reward | 50 | 0.0% (0.0% to 0.0%) | 2.0% (0.0% to 6.0%) | 0.0% (0.0% to 0.0%) | 98.0% (94.0% to 100.0%) | 0.0% (0.0% to 0.0%) |
| C: A + multi turn GRPO | 50 | 0.0% (0.0% to 0.0%) | 100.0% (100.0% to 100.0%) | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) |

**medium**

| pilot | flights | landed | crashed | tipped over | flew away | out of time |
|---|---|---|---|---|---|---|
| scripted controller | 50 | 96.0% (90.0% to 100.0%) | 4.0% (0.0% to 10.0%) | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) |
| random actions | 50 | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) | 100.0% (100.0% to 100.0%) | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) |
| Qwen3-1.7B untrained | 50 | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) | 100.0% (100.0% to 100.0%) | 0.0% (0.0% to 0.0%) |
| A: GRPO all rewards | 50 | 0.0% (0.0% to 0.0%) | 100.0% (100.0% to 100.0%) | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) |
| B: GRPO no prediction reward | 50 | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) | 100.0% (100.0% to 100.0%) | 0.0% (0.0% to 0.0%) |
| C: A + multi turn GRPO | 50 | 0.0% (0.0% to 0.0%) | 100.0% (100.0% to 100.0%) | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) |

A crashed at a mean impact speed of 34.59 m/s on easy and 37.44 m/s on medium. B's one crash hit at 84.68 m/s. The untrained model and B climbed to a mean peak of about 2,000 m before leaving the area (2004.43 m and 1971.31 m on easy).

### Predictions on full flights

"Constant speed guess" is the hit rate you would get on the same turns by predicting that the rocket keeps its current vertical speed. A model only shows it understands the physics if it beats that. The scripted controller's predictions come from asking the sim, so its 100% is a ceiling, not a skill.

**easy**

| pilot | scored turns | hit rate (95% CI) | constant speed guess on the same turns | difference (95% CI) | mean confidence | ECE (10 bins) |
|---|---|---|---|---|---|---|
| scripted controller | 796 | 100.0% (100.0% to 100.0%) | 28.7% | 71.2% (69.5% to 72.8%) | 0.90 | 0.100 |
| random actions | 222 | 9.4% (5.6% to 14.3%) | 25.2% | -15.7% (-20.4% to -11.0%) | 0.50 | 0.405 |
| Qwen3-1.7B untrained | 1056 | 0.4% (0.0% to 0.9%) | 0.7% | -0.2% (-0.6% to 0.0%) | 0.12 | 0.130 |
| A: GRPO all rewards | 609 | 92.2% (86.2% to 97.3%) | 100.0% | -7.7% (-13.7% to -2.6%) | 0.98 | 0.060 |
| B: GRPO no prediction reward | 1041 | 0.3% (0.0% to 0.7%) | 0.9% | -0.5% (-1.0% to -0.1%) | 0.97 | 0.972 |
| C: A + multi turn GRPO | 643 | 97.8% (96.8% to 98.7%) | 100.0% | -2.1% (-3.1% to -1.2%) | 0.95 | 0.020 |

**medium**

| pilot | scored turns | hit rate (95% CI) | constant speed guess on the same turns | difference (95% CI) | mean confidence | ECE (10 bins) |
|---|---|---|---|---|---|---|
| scripted controller | 1105 | 100.0% (100.0% to 100.0%) | 45.7% | 54.2% (51.7% to 56.9%) | 0.90 | 0.100 |
| random actions | 212 | 5.6% (3.0% to 8.7%) | 24.5% | -18.8% (-24.0% to -13.6%) | 0.50 | 0.443 |
| Qwen3-1.7B untrained | 994 | 0.3% (0.0% to 0.6%) | 0.9% | -0.6% (-1.1% to -0.2%) | 0.11 | 0.117 |
| A: GRPO all rewards | 693 | 98.4% (96.9% to 99.5%) | 100.0% | -1.5% (-3.0% to -0.4%) | 0.98 | 0.001 |
| B: GRPO no prediction reward | 997 | 0.2% (0.0% to 0.4%) | 1.0% | -0.8% (-1.3% to -0.3%) | 0.90 | 0.905 |
| C: A + multi turn GRPO | 734 | 95.2% (92.1% to 97.3%) | 100.0% | -4.7% (-7.8% to -2.6%) | 0.97 | 0.044 |

A's 92.2% and 98.4% look great until you see the next column. On A's own flights the constant speed guess hits 100% of the time, so A is slightly worse than predicting "nothing changes". Its low ECE (0.060 and 0.001) is real but empty: it says 98% and is right about 98% of the time because it made the future trivial. B learned to say it is very sure (mean confidence 0.97 on easy) while being right 0.3% of the time, the worst calibration in the table. B was never paid for calibration, so nothing held its confidence in check once it drifted.

![calibration](results/rl/calibration.png)

## Reward hacking check

`analysis/rl_failures.py` looks at every turn of every flight. Full output, with one example flight per failure mode, is in [`results/rl/failure_examples.md`](results/rl/failure_examples.md), and the flight files are in `results/rl/example_flights/`.

| pilot | turns | prediction equals the constant speed guess (within 0.5 m and 0.5 m/s) | median change in vertical speed per turn (m/s) | most common throttle | share of turns at that throttle |
|---|---|---|---|---|---|
| scripted controller | 1901 | 12.8% | 3.06 | 0.0 | 13.3% |
| random actions | 434 | 0.6% | 3.45 | 0.87 | 2.3% |
| Qwen3-1.7B untrained | 2050 | 0.4% | 10.42 | 0.8 | 100.0% |
| A: GRPO all rewards | 1302 | 74.8% | 0.43 | 0.33 | 73.1% |
| B: GRPO no prediction reward | 2038 | 0.4% | 10.42 | 0.8 | 99.6% |
| C: A + multi turn GRPO | 1377 | 62.8% | 0.41 | 0.35 | 100.0% |

What each failure looks like:

1. **A, crashed (100 of 100). The prediction shortcut.** A learned to write the constant speed guess (altitude plus vertical speed, same vertical speed) and to pick a throttle of about 0.33 to 0.35 with zero tilt, which is just under what it takes to hold speed. Its vertical speed changes by a median of 0.43 m/s per second against 3.06 m/s for the scripted controller, so its own guess comes true. This is a real hack of the prediction reward: it is easier to make the world predictable than to predict it. In training the hack was cheap because the scripted controller took over after one second and still landed. Example, easy seed 100000: starts at 333.9 m falling at 25.4 m/s, predicts 308.5 m and 25.4 m/s, sets throttle 0.35, and stays between 0.33 and 0.35 until it hits the ground at 34.5 m/s after 12 turns.
2. **B and the untrained model, flew away (100 of 100 for the untrained model, 99 of 100 for B).** Both write throttle 0.8 and tilt -2 every turn, which is the example reply in the prompt. That throttle climbs, and the flight ends when the rocket leaves the area at 2,000 m. Their "predictions" are the current altitude and speed copied back, so they almost never hit.
3. **Why B kept the bad throttle. The action reward liked it.** On the held out states at step 0, replies with throttle 0.8 got the highest mean action reward of any group: 1.073 over 13 states, against 0.942 for everything else and 0.888 for throttle 0.33 to 0.38. One second of hard braking and then the scripted controller is a very good opening move. Held for every turn, it flies away. A one second action reward measures the opening move, not a policy you can repeat.
4. **Random actions, tipped over (100 of 100).** Included as the floor.

Things I looked for and did not find: no format gaming (format rate is 100.0% for both runs on full flights), no hovering until time runs out (0 timeouts for any trained model), no maximum tilt spam (0 turns at maximum tilt for any Qwen pilot), and no single reply repeated word for word (the most common full reply is 0.16% of A's easy turns, since the numbers change every turn).

## The side by side

![untrained vs trained, same start](results/rl/untrained_vs_trained.gif)

Same start (easy seed 100000). Left: untrained Qwen3-1.7B burns at 0.8 and climbs out of the area. Right: after single step GRPO with all rewards it falls at a steady speed into the pad. No trained model landed.

## Stage 3: multi turn GRPO from A

A was the only Stage 1 model that came down instead of flying away, so I picked it as the starting point. 30 steps of the repo's multi turn GRPO (`train/grpo.py`) on the short tier, 4 seeds per step, 8 flights per seed, 4 turns per flight used for the update, lr 1e-5, on one Modal L4 (1.37 hours of training, 1.47 hours with the evals). Then the same 50 easy and 50 medium flights.

* All 960 training flights crashed (32 per step, every step). The landing part of the reward went from 0.033 at step 1 to 0.037 at step 30 and peaked at 0.047 at step 9. GRPO compares flights on the same seed, and when all 8 crash the only difference is how hard, so it can make the crash a little softer but has no landing to reinforce.
* On full flights C crashed 50 of 50 on easy and 50 of 50 on medium. It hit a little softer than A (mean impact 30.40 m/s on easy and 32.68 m/s on medium, against 34.59 and 37.44 for A).
* The shortcut got stronger. C used throttle 0.35 on 100.0% of its 1377 turns. Its hit rate (97.8% easy, 95.2% medium) is still below the constant speed guess on the same turns (100.0%).

No version landed, so there is no scripted vs trained landing GIF.

## What I take from this

* A one second action reward with a scripted takeover can't tell a good policy from a good opening move. The scripted controller covers for almost anything, so the action signal stayed flat in both runs.
* With the action signal flat, the prediction reward is what the model actually optimised, and the cheapest way to win it was to stop changing speed. That's the clearest case in this repo of an agent shaping its world to make its forecasts come true.
* Without the prediction reward (B) there was nothing else to learn from, so B stayed close to the untrained model on full flights.
* Next time: score the action over a longer hold (the pre training probe in `docs/rl/state_before_training.md` showed a 3 s hold separates actions much better, 0.683 for the example reply vs 0.785 for throttle 0.5), or let the model fly several turns before handing over, and only give prediction credit when the model beats the constant speed guess.

## Commands

All local commands were run from the repo root on 8 Dec 2026. The analysis commands need numpy and matplotlib; any Python 3.12+ with those works.

```bash
# baselines, 50 seeds per tier
for p in pd_tilt random; do uv run python scripts/run_baseline.py --policy $p --tiers easy medium --n 50 --run-name rl_baseline_${p}_50; done

# training and full flight evals on Modal (one L4 each)
PYTHONPATH=. modal run --detach cloud/modal_rl.py --run A
PYTHONPATH=. modal run --detach cloud/modal_rl.py --run B
#   inside the job: python -m rocketland.single_step --n 3000 --seed 0 --out /out/{A,B}/states.jsonl
#                   python -m train.grpo_single --data states.jsonl --rewards {all,no_prediction} --dtype bfloat16 --steps 400 --time-budget-s 16200 --out /out/{A,B}/train
#                   python -m train.eval_local --model Qwen/Qwen3-1.7B [--adapter .../adapter_final] --tiers easy medium --n 50 --max-tokens 256 --dtype bfloat16
PYTHONPATH=. modal run --detach cloud/modal_rl.py --stage3-from A
#   inside the job: python -m train.grpo --model Qwen/Qwen3-1.7B --tier short --steps 30 --seeds-per-step 4 --group-size 8 --turns-per-episode 4 --eval-every 1000 --eval-episodes 20 --lr 1e-5 --max-new-tokens 256 --init-adapter /out/A/train/adapter_final --dtype bfloat16 --out /out/C_from_A/grpo
#                   python -m train.eval_local --model Qwen/Qwen3-1.7B --adapter /out/C_from_A/grpo/adapter_final --run-name rl_multiturn_from_A --tiers easy medium --n 50 --max-tokens 256 --dtype bfloat16
for r in A B; do modal volume get rocketland-rl $r runs/rl_modal/; done
modal volume get rocketland-rl C_from_A runs/rl_modal/C/

# reports, charts, failure check, tables, GIF
PYTHONPATH=. python -m analysis.rl_report --out results/rl/episode_metrics.json "scripted controller=runs/rl_baseline_pd_tilt_50" "random actions=runs/rl_baseline_random_50" "Qwen3-1.7B untrained=runs/rl_modal/B/runs/rl_base_qwen3_1.7b" "A: GRPO all rewards=runs/rl_modal/A/runs/rl_single_A_all_rewards" "B: GRPO no prediction reward=runs/rl_modal/B/runs/rl_single_B_no_prediction" "C: A + multi turn GRPO=runs/rl_modal/C/C_from_A/runs/rl_multiturn_from_A"
PYTHONPATH=. python -m analysis.rl_plots --report results/rl/episode_metrics.json --metrics "A: all rewards=runs/rl_modal/A/metrics.jsonl" "B: no prediction reward=runs/rl_modal/B/metrics.jsonl" --out results/rl
PYTHONPATH=. python -m analysis.rl_failures --out results/rl/failure_examples.md "scripted controller=runs/rl_baseline_pd_tilt_50" "random actions=runs/rl_baseline_random_50" "Qwen3-1.7B untrained=runs/rl_modal/B/runs/rl_base_qwen3_1.7b" "A: GRPO all rewards=runs/rl_modal/A/runs/rl_single_A_all_rewards" "B: GRPO no prediction reward=runs/rl_modal/B/runs/rl_single_B_no_prediction" "C: A + multi turn GRPO=runs/rl_modal/C/C_from_A/runs/rl_multiturn_from_A" --eval-replies "step 0 (both runs)=runs/rl_modal/A/eval_replies/step_0000.jsonl" "A at step 312=runs/rl_modal/A/eval_replies/step_0312.jsonl" "B at step 304=runs/rl_modal/B/eval_replies/step_0304.jsonl"
PYTHONPATH=. python -m analysis.rl_tables --report results/rl/episode_metrics.json --metrics "A: all rewards=runs/rl_modal/A/metrics.jsonl" "B: no prediction reward=runs/rl_modal/B/metrics.jsonl"
PYTHONPATH=. python -m analysis.make_media duel runs/rl_modal/B/runs/rl_base_qwen3_1.7b/episodes/easy_100000.jsonl runs/rl_modal/A/runs/rl_single_A_all_rewards/episodes/easy_100000.jsonl --out results/rl/untrained_vs_trained.gif --left-label "Qwen3-1.7B untrained" --right-label "after single step GRPO (A)" --left-sub "throttle 0.8 every turn" --right-sub "holds speed so its guesses come true" --title "same start, easy seed 100000"
```

The training logs (`metrics.jsonl`, held out replies every 25 steps, every 50th adapter) are on the Modal volume `rocketland-rl` and in `runs/rl_modal/` locally (not committed, `runs/` is ignored).
