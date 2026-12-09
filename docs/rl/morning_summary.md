1. Trained Qwen3-1.7B with GRPO on Modal (L4s, one H100 for R), at most $39.54 of credit over two days (docs/rl/compute.md).
2. A (all rewards) hacked the prediction reward: it holds throttle about 0.33 and predicts "nothing changes". Crashed 100/100.
3. B (no prediction reward) flew away 99/100 like the untrained model. C (multi turn GRPO from A) crashed 100/100.
4. D (paid only for beating the constant speed guess) found the mirror hack: throttle 0.9 so the guess fails. Flew away 99/100.
5. E (A's rewards, advantages scaled per step) slowed the hack but didn't stop it. Crashed 100/100, harder than A.
6. F (skill reward, 3 s hold, per step scaling) was heading where D went when the $40 cap stopped it at step 97.
7. R (reverse curriculum from the SFT model) is the first run with landings in training: 87% at a 3 s handover, 8% to 54% at 5 s.
8. R stalled at the 8 s handover (0 to 14%) and landed 1 of 20 full held out flights at best before the cap stopped it.
9. Next: score predictions on states the model didn't choose, and a finer curriculum (5, 6, 7, 8 s) on free Kaggle GPUs.
10. Everything is in RESULTS.md, results/rl/ and the README "Results after RL" section. X drafts are in drafts/x_posts.md (not in git).
