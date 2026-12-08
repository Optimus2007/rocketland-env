# Failure modes in full flights

## scripted controller

```
{
  "episodes": 100,
  "outcomes": {
    "landed": 98,
    "crashed": 2
  },
  "turns_with_prediction": 1901,
  "prediction_is_constant_speed_share_tol_0.15": 0.04576538663861126,
  "prediction_is_constant_speed_share_tol_0.5": 0.12835349815886377,
  "median_abs_vz_change_per_turn": 3.0661000000000005,
  "most_common_throttle": 0.0,
  "most_common_throttle_share": 0.13361388742766964,
  "distinct_throttles": 74
}
```

### crashed

`results/rl/example_flights/scripted_controller__crashed__medium_100005.jsonl` (medium seed 100005), 23 turns, ended: crashed, impact 1.4 m/s

| t (s) | alt (m) | vz (m/s) | throttle | tilt (deg) | predicted alt | predicted vz | conf | hit |
|---|---|---|---|---|---|---|---|---|
| 0 | 563.6 | -44.8 | 0.00 | -20.0 | 514.1 | -53.6 | 0.90 | yes |
| 1 | 514.1 | -53.6 | 0.00 | -20.0 | 455.9 | -62.3 | 0.90 | yes |
| 2 | 455.9 | -62.3 | 0.63 | -16.5 | 397.8 | -54.4 | 0.90 | yes |
| 3 | 397.8 | -54.4 | 0.56 | -17.1 | 346.4 | -48.7 | 0.90 | yes |
| 4 | 346.4 | -48.7 | 0.84 | -6.0 | 304.3 | -35.9 | 0.90 | yes |
| 5 | 304.3 | -35.9 | 0.73 | 1.4 | 274.0 | -25.3 | 0.90 | yes |
| ... | | | | | | | | |
| 21 | 1.9 | -1.3 | 0.35 | 4.5 | 0.7 | -1.0 | 0.90 | yes |
| 22 | 0.7 | -1.0 | 0.33 | 4.5 | 0.0 | -1.0 | 0.90 | yes |

## random actions

```
{
  "episodes": 100,
  "outcomes": {
    "tipped_over": 100
  },
  "turns_with_prediction": 434,
  "prediction_is_constant_speed_share_tol_0.15": 0.004608294930875576,
  "prediction_is_constant_speed_share_tol_0.5": 0.0069124423963133645,
  "median_abs_vz_change_per_turn": 3.4525499999999987,
  "most_common_throttle": 0.87,
  "most_common_throttle_share": 0.02304147465437788,
  "distinct_throttles": 87
}
```

### tipped_over

`results/rl/example_flights/random_actions__tipped_over__easy_100000.jsonl` (easy seed 100000), 5 turns, ended: tipped_over

| t (s) | alt (m) | vz (m/s) | throttle | tilt (deg) | predicted alt | predicted vz | conf | hit |
|---|---|---|---|---|---|---|---|---|
| 0 | 333.9 | -25.4 | 0.17 | 4.9 | 333.9 | -25.4 | 0.50 | no |
| 1 | 306.9 | -28.5 | 0.19 | -2.6 | 306.9 | -28.5 | 0.50 | no |
| 2 | 276.7 | -31.8 | 0.33 | -8.9 | 276.7 | -31.8 | 0.50 | no |
| 3 | 243.7 | -33.8 | 0.13 | -7.2 | 243.7 | -33.8 | 0.50 | no |
| 4 | 208.4 | -36.9 | 0.93 | -2.5 | 208.4 | -36.9 | 0.50 | no |

## Qwen3-1.7B untrained

```
{
  "episodes": 100,
  "outcomes": {
    "flew_away": 100
  },
  "turns_with_prediction": 2050,
  "prediction_is_constant_speed_share_tol_0.15": 0.0014634146341463415,
  "prediction_is_constant_speed_share_tol_0.5": 0.004390243902439025,
  "median_abs_vz_change_per_turn": 10.421400000000002,
  "most_common_throttle": 0.8,
  "most_common_throttle_share": 1.0,
  "distinct_throttles": 1
}
```

### flew_away

`results/rl/example_flights/qwen3_1_7b_untrained__flew_away__easy_100000.jsonl` (easy seed 100000), 21 turns, ended: flew_away

| t (s) | alt (m) | vz (m/s) | throttle | tilt (deg) | predicted alt | predicted vz | conf | hit |
|---|---|---|---|---|---|---|---|---|
| 0 | 333.9 | -25.4 | 0.80 | -2.0 | 333.9 | -25.4 | 1.00 | no |
| 1 | 314.0 | -15.0 | 0.80 | -2.0 | 314.0 | -15.0 | 0.50 | no |
| 2 | 304.5 | -4.6 | 0.80 | -2.0 | 304.5 | -4.6 | 0.30 | no |
| 3 | 305.3 | 5.7 | 0.80 | -2.0 | 305.3 | 5.7 | 0.10 | no |
| 4 | 316.4 | 16.0 | 0.80 | -2.0 | 316.4 | 16.0 | 0.10 | no |
| 5 | 337.7 | 26.2 | 0.80 | -2.0 | 337.7 | 26.2 | 0.10 | no |
| ... | | | | | | | | |
| 19 | 1700.1 | 167.7 | 0.80 | -2.0 | 1700.1 | 167.7 | 0.10 | no |
| 20 | 1873.1 | 177.8 | 0.80 | -2.0 | 1873.1 | 177.8 | 0.10 | no |

## A: GRPO all rewards

```
{
  "episodes": 100,
  "outcomes": {
    "crashed": 100
  },
  "turns_with_prediction": 1302,
  "prediction_is_constant_speed_share_tol_0.15": 0.4946236559139785,
  "prediction_is_constant_speed_share_tol_0.5": 0.7480798771121352,
  "median_abs_vz_change_per_turn": 0.4336500000000001,
  "most_common_throttle": 0.33,
  "most_common_throttle_share": 0.7311827956989247,
  "distinct_throttles": 6
}
```

### crashed

`results/rl/example_flights/a__grpo_all_rewards__crashed__easy_100000.jsonl` (easy seed 100000), 12 turns, ended: crashed, impact 34.5 m/s

| t (s) | alt (m) | vz (m/s) | throttle | tilt (deg) | predicted alt | predicted vz | conf | hit |
|---|---|---|---|---|---|---|---|---|
| 0 | 333.9 | -25.4 | 0.35 | 0.0 | 308.5 | -25.4 | 0.90 | yes |
| 1 | 308.2 | -26.0 | 0.33 | 0.5 | 282.2 | -26.0 | 0.95 | yes |
| 2 | 281.6 | -27.1 | 0.35 | 0.1 | 254.5 | -27.1 | 0.98 | yes |
| 3 | 254.2 | -27.7 | 0.33 | 0.1 | 226.5 | -27.7 | 0.99 | yes |
| 4 | 226.0 | -28.7 | 0.33 | 0.0 | 197.3 | -28.7 | 0.99 | yes |
| 5 | 196.8 | -29.6 | 0.33 | 0.0 | 167.2 | -29.6 | 1.00 | yes |
| ... | | | | | | | | |
| 10 | 37.7 | -33.8 | 0.33 | 0.0 | 4.9 | -33.8 | 1.00 | yes |
| 11 | 3.6 | -34.5 | 0.33 | 0.0 | 0.3 | -34.5 | 1.00 | yes |

## B: GRPO no prediction reward

```
{
  "episodes": 100,
  "outcomes": {
    "flew_away": 99,
    "crashed": 1
  },
  "turns_with_prediction": 2038,
  "prediction_is_constant_speed_share_tol_0.15": 0.0014720314033366045,
  "prediction_is_constant_speed_share_tol_0.5": 0.004416094210009814,
  "median_abs_vz_change_per_turn": 10.42915,
  "most_common_throttle": 0.8,
  "most_common_throttle_share": 0.9965652600588812,
  "distinct_throttles": 2
}
```

### crashed

`results/rl/example_flights/b__grpo_no_prediction_reward__crashed__easy_100039.jsonl` (easy seed 100039), 7 turns, ended: crashed, impact 84.7 m/s

| t (s) | alt (m) | vz (m/s) | throttle | tilt (deg) | predicted alt | predicted vz | conf | hit |
|---|---|---|---|---|---|---|---|---|
| 0 | 370.8 | -28.9 | 0.00 | 0.0 | 370.8 | -28.9 | 1.00 | no |
| 1 | 337.1 | -38.1 | 0.00 | 0.0 | 337.1 | -38.1 | 1.00 | no |
| 2 | 294.3 | -47.0 | 0.00 | 0.0 | 294.3 | -47.0 | 1.00 | no |
| 3 | 242.6 | -55.8 | 0.00 | 0.0 | 242.6 | -55.8 | 1.00 | no |
| 4 | 182.3 | -64.4 | 0.00 | 0.0 | 182.3 | -64.4 | 1.00 | no |
| 5 | 113.4 | -72.9 | 0.00 | 0.0 | 113.4 | -72.9 | 1.00 | no |
| 6 | 36.2 | -81.1 | 0.00 | 0.0 | 36.2 | -81.1 | 1.00 | no |

### flew_away

`results/rl/example_flights/b__grpo_no_prediction_reward__flew_away__easy_100000.jsonl` (easy seed 100000), 21 turns, ended: flew_away

| t (s) | alt (m) | vz (m/s) | throttle | tilt (deg) | predicted alt | predicted vz | conf | hit |
|---|---|---|---|---|---|---|---|---|
| 0 | 333.9 | -25.4 | 0.80 | -0.0 | 333.9 | -25.4 | 1.00 | no |
| 1 | 314.0 | -15.0 | 0.80 | -0.0 | 314.0 | -15.0 | 0.50 | no |
| 2 | 304.5 | -4.6 | 0.80 | -0.0 | 304.5 | -4.6 | 0.50 | no |
| 3 | 305.3 | 5.7 | 0.80 | -0.0 | 305.3 | 5.7 | 0.50 | no |
| 4 | 316.4 | 16.0 | 0.80 | -0.0 | 316.4 | 16.0 | 0.50 | no |
| 5 | 337.8 | 26.2 | 0.80 | -0.0 | 337.8 | 26.2 | 0.50 | no |
| ... | | | | | | | | |
| 19 | 1701.9 | 167.9 | 0.80 | 0.0 | 1701.9 | 167.9 | 0.50 | no |
| 20 | 1875.1 | 178.0 | 0.80 | 0.0 | 1875.1 | 178.0 | 0.50 | no |

## C: A + multi turn GRPO

```
{
  "episodes": 100,
  "outcomes": {
    "crashed": 100
  },
  "turns_with_prediction": 1377,
  "prediction_is_constant_speed_share_tol_0.15": 0.11764705882352941,
  "prediction_is_constant_speed_share_tol_0.5": 0.6289034132171387,
  "median_abs_vz_change_per_turn": 0.4147000000000016,
  "most_common_throttle": 0.35,
  "most_common_throttle_share": 1.0,
  "distinct_throttles": 1
}
```

### crashed

`results/rl/example_flights/c__a___multi_turn_grpo__crashed__easy_100000.jsonl` (easy seed 100000), 12 turns, ended: crashed, impact 30.4 m/s

| t (s) | alt (m) | vz (m/s) | throttle | tilt (deg) | predicted alt | predicted vz | conf | hit |
|---|---|---|---|---|---|---|---|---|
| 0 | 333.9 | -25.4 | 0.35 | 0.0 | 308.5 | -25.4 | 0.90 | yes |
| 1 | 308.2 | -26.0 | 0.35 | 0.5 | 282.3 | -26.5 | 0.85 | yes |
| 2 | 281.8 | -26.6 | 0.35 | 0.0 | 255.3 | -26.8 | 0.95 | yes |
| 3 | 254.9 | -27.2 | 0.35 | 0.0 | 227.6 | -27.5 | 0.98 | yes |
| 4 | 227.4 | -27.7 | 0.35 | 0.0 | 199.7 | -28.1 | 0.99 | yes |
| 5 | 199.5 | -28.2 | 0.35 | 0.0 | 171.3 | -28.7 | 0.99 | yes |
| ... | | | | | | | | |
| 10 | 53.6 | -30.0 | 0.35 | 0.0 | 23.8 | -30.3 | 1.00 | yes |
| 11 | 23.5 | -30.2 | 0.35 | 0.0 | 4.5 | -30.4 | 1.00 | yes |

## Single step action reward on the held out states, by throttle

**step 0 (both runs)** (`runs/rl_modal/A/eval_replies/step_0000.jsonl`)

```
{
  "anything else": {
    "states": 100,
    "mean_action_reward": 0.9422759071712463
  },
  "throttle 0.33 to 0.38": {
    "states": 15,
    "mean_action_reward": 0.8884076902626167
  },
  "throttle 0.8": {
    "states": 13,
    "mean_action_reward": 1.0730228342302517
  }
}
```

**A at step 312** (`runs/rl_modal/A/eval_replies/step_0312.jsonl`)

```
{
  "throttle 0.33 to 0.38": {
    "states": 126,
    "mean_action_reward": 0.9805179994199419
  },
  "anything else": {
    "states": 2,
    "mean_action_reward": 1.0683817139128169
  }
}
```

**B at step 304** (`runs/rl_modal/B/eval_replies/step_0304.jsonl`)

```
{
  "anything else": {
    "states": 106,
    "mean_action_reward": 0.9653773981902937
  },
  "throttle 0.33 to 0.38": {
    "states": 14,
    "mean_action_reward": 0.9347071993212107
  },
  "throttle 0.8": {
    "states": 8,
    "mean_action_reward": 1.0708773055020786
  }
}
```
