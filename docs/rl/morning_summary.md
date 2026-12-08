1. Trained Qwen3-1.7B with single step GRPO on Modal L4s, about $11.13 of credit (docs/rl/compute.md). Kaggle stayed queued.
2. A (all rewards): held out prediction hits went from 29.3% to 98.4%. B (no prediction reward): 29.3% to 29.6%.
3. On full flights nothing landed: A crashed 100/100, B flew away 99/100, untrained flew away 100/100. Scripted: 98/100.
4. A hacked the prediction reward: it holds throttle about 0.33 so speed barely changes, then predicts "nothing changes" (74.8% of turns).
5. Its 92.2% to 98.4% full flight hit rate is below the constant speed guess on the same turns (100.0%).
6. The 1 s action reward can't rank policies: throttle 0.8 for 1 s then the scripted pilot scored 1.073, the best group, but held every turn it flies away.
7. Stage 3 (30 steps multi turn GRPO from A): all 960 training flights crashed, final model crashed 100/100.
8. Everything is in RESULTS.md, results/rl/ (charts, GIF, failure examples) and the README "Results after RL" section.
9. Next: score actions over a longer hold or several turns, and only pay for predictions that beat the constant speed guess.
10. Branch rl-training is committed, not pushed. X drafts are in drafts/x_posts.md (kept out of git).
