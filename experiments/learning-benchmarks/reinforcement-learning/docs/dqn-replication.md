# DQN replication protocol

Freeze the four previously tested combinations of loss and target, the 100,000-step endpoint, and all training settings. Use 20 new training seeds (101–120 inclusive) and the same 100 environment resets (800000–800099) for every policy. Primary contrast: final Double DQN minus vanilla return under squared loss. Secondary contrasts: target under Huber and squared minus Huber within each target. Report all seeds, including ties and failures. Compute percentile bootstrap intervals by resampling paired training seeds (50,000 draws, RNG seed 420). These intervals condition on the reset bank. The 500-step cap limits discrimination among successful policies.

Separately replay the original five seeds on the new reset bank. Record action switches and episode endings (angle, cart position, both, time limit). Keep this exploratory diagnosis separate from the new-seed inference.

## Diagnostic interpretation

The original seed 37 vanilla policy averaged 64.3 steps on the common starts (58 position failures, 42 angle failures); the Double policy averaged 135.32. Their 50k development returns were 291.53 and 306.63. By 100k those returns had fallen to 54.03 and 135.80 on the same development starts. Final weights therefore conceal substantial within-run instability for this seed.

The value probe uses 10,000 transitions under a seeded random-action policy, including 457 physical failures. With reward +1 and discount 0.99 the discounted value cannot exceed 100. Across the ten original checkpoints per loss (five seeds times two targets), the median checkpoint's median maximum Q was about 35,983 under Huber and 97 under squared loss. Terminal targets are exactly +1, so terminal residuals can be checked directly without a target-network snapshot. Median checkpoint-level absolute terminal errors were about 8,235 and 73 respectively. Huber caps the magnitude of the per-sample loss derivative at one; squared loss retains larger corrections. The probe measures final predictions on random-policy states. It cannot establish which replay updates initiated the divergence.

## Replication results

Squared loss beat Huber on all 20 paired seeds for each target. Vanilla averaged 420.13 versus 9.35 steps; Double averaged 456.46 versus 9.35. The squared-loss Double-minus-vanilla difference was +36.33 steps (paired 95% bootstrap interval −34.97 to +103.75). Double won on ten seeds, tied on five, and lost on five. Fifteen Double policies and ten vanilla policies lasted all 500 steps on all 100 starts. The original five-seed estimate favored vanilla by 13.67 steps; the fresh sample favors Double but still admits effects in either direction. The effect of loss choice replicated more consistently than the effect of the target rule.
