# Compute used for the RL runs (8 to 10 Dec 2026)

**Provider: Modal.** One NVIDIA L4 per job, plus one H100 for the curriculum run R. At most $39.54 of Modal credit over both days, nothing billed to a card.

## Order tried

1. **Kaggle (free).** I built a kernel (`kaggle/rl_single/make_kernel.py`) and sent a short smoke test first. It sat in Kaggle's queue for over 30 minutes without starting, so I moved on. It was still queued at 17:08 IST. No new accounts or payment methods were added.
2. **Modal (cap $25, raised to $40 on the evening of 8 Dec).** Used for everything below (`cloud/modal_rl.py`).
3. **HF Jobs.** Not needed.

## Jobs

| job | GPU | wall clock | what it did |
|---|---|---|---|
| smoke tests | L4 | a few minutes each | checked the image, then the out of memory fix |
| A first try, B first try | L4 | stopped early | B ran out of GPU memory at step 7, both stopped and relaunched after the fix |
| A | L4 | 4.61 h | 4.53 h training (312 steps), then 50 easy + 50 medium flights |
| B | L4 | 4.77 h | 4.54 h training (304 steps), then 100 flights for B and 100 for the untrained model |
| Stage 3 (C, from A) | L4 | 1.47 h | 30 steps of multi turn GRPO, then 100 flights |
| D | L4 | 3.18 h | 3.03 h training (167 steps), then 100 flights |
| E | L4 | 3.12 h | 3.04 h training (173 steps), then 100 flights |
| F | L4 | about 3.3 h | stopped by the cap at step 97, no flights |
| R smoke test | H100 | a few minutes | checked the curriculum code, model landed 7 of 8 and 8 of 8 at the 3 s level |
| R | H100 | about 2.2 h | stopped by the cap at step 54, held out checks at steps 0, 25, 50 |
| R2 (Kaggle, 9 to 10 Dec) | 2 x T4, free | 11.05 h | setup and training ended at 9.49 h (21 steps, from R's step 25 adapter), held out checks at steps 0, 10, 20, then 50 easy + 50 medium flights (1.55 h) |
| R3 smoke test (10 Dec) | H100 | 3.6 min | 2 small steps from R2's adapter, no flights |
| R3 (10 Dec) | H100 | 3.64 h | 70 steps from R2's final adapter, held out checks at steps 0, 25, 50, then 50 easy + 50 medium flights |
| dark room probe (10 Dec) | H100, one per model | 15 min Qwen3 32B, 8 min gpt-oss-20b, plus about 18 min for a gpt-oss-120b try that ran out of GPU memory | vLLM server inside the job, 60 flights per model |

The wall clock numbers come from `timings.json` and the job logs on the volume `rocketland-rl`, and for R2 from the Kaggle kernel output (`timings.json`). R2 cost nothing: Kaggle's free GPU quota, about 11 of the 30 weekly hours.

R3 had its own $20 cap. Modal's metered total was $100.33 at 10:46 IST on 10 Dec with no other app running, and $118.17 right after R3 stopped at 14:30 (later shown as $118.00, Modal revises it). So R3 and its smoke test used at most $17.84 of credit, billed cost $0.00. A watcher polled the total every 5 minutes, ready to stop the app at $119.80; it never had to.

## Cost

Measured with `modal billing summary` (metered cost for the current cycle, all paid by credits):

| when (IST) | metered |
|---|---|
| before my first job | $12.81 |
| A and B launched (11:59) | $13.50 |
| A and B finished (17:03) | $22.75 |
| Stage 3 finished (18:34) | $23.94 |
| D, E, F running, R launched (22:11) | $27.72 |
| 23:25 | $35.95 |
| cap guard stopped F and R (00:22, 9 Dec) | $52.35 |

So the first day used at most $23.94 - $12.81 = $11.13, and everything together at most $52.35 - $12.81 = $39.54. That's an upper bound, because another Modal app on the same account was also running until about 12:00 and its usage is in the same total. Billed cost stayed at $0.00 throughout. The $25 cap was never close.


### The night of 8 to 9 Dec

The cap was raised to $40 above the $12.81 starting point, so a watcher (polling `modal billing summary` every 5 minutes) stopped any running `rocketland-rl` job once the metered total passed $51.50. It fired at 00:22 IST with $52.35 metered, which stopped F and R. D and E had already finished.

The $39.54 is an upper bound again. Another app on the same account (`balancezero`, not part of this repo) was running through the night and its usage is in the same total. From Modal's list prices (about $0.80 an hour for an L4 and $3.95 for an H100) the RL jobs themselves come to roughly $32, so the other app probably accounts for the rest. That's an estimate, not a measurement.

The dark room probe had a $6 cap: $117.81 metered at 17:54 IST on 10 Dec with nothing running, $121.56 after the last job, so $3.75 of credit including the failed starts. A watcher polled every 3 minutes, ready to stop the app at $123.30.
