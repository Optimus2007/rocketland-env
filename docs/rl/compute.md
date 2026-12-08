# Compute used for the RL runs (8 Dec 2026)

**Provider: Modal, one NVIDIA L4 per job.** About $11.13 of Modal credit, nothing billed to a card.

## Order tried

1. **Kaggle (free).** I built a kernel (`kaggle/rl_single/make_kernel.py`) and sent a short smoke test first. It sat in Kaggle's queue for over 30 minutes without starting, so I moved on. It was still queued at 17:08 IST. No new accounts or payment methods were added.
2. **Modal (cap $25).** Used for everything below (`cloud/modal_rl.py`).
3. **HF Jobs.** Not needed.

## Jobs

| job | GPU | wall clock | what it did |
|---|---|---|---|
| smoke tests | L4 | a few minutes each | checked the image, then the out of memory fix |
| A first try, B first try | L4 | stopped early | B ran out of GPU memory at step 7, both stopped and relaunched after the fix |
| A | L4 | 4.61 h | 4.53 h training (312 steps), then 50 easy + 50 medium flights |
| B | L4 | 4.77 h | 4.54 h training (304 steps), then 100 flights for B and 100 for the untrained model |
| Stage 3 (C, from A) | L4 | 1.47 h | 30 steps of multi turn GRPO, then 100 flights |

The wall clock numbers come from `timings.json` and the job logs on the volume `rocketland-rl`.

## Cost

Measured with `modal billing summary` (metered cost for the current cycle, all paid by credits):

| when (IST) | metered |
|---|---|
| before my first job | $12.81 |
| A and B launched (11:59) | $13.50 |
| A and B finished (17:03) | $22.75 |
| Stage 3 finished (18:34) | $23.94 |

So this work used at most $23.94 - $12.81 = $11.13. That's an upper bound, because another Modal app on the same account was also running until about 12:00 and its usage is in the same total. Billed cost stayed at $0.00 throughout. The $25 cap was never close.
