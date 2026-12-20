# CartPole tabular score experiment

Primary outcome: greedy episode length in the original environment (maximum 500). Prespecified baseline: the selected 324-state coarse grid, alpha 0.05, gamma 0.97, and the original epsilon schedule. Fix 100,000 training interactions per model. Change only the coordinate used for pole-angle binning. Replace theta with theta + t × angular velocity + c × (cart position + cart velocity × 1 second). The corrected coordinate can distinguish a falling pole from one returning toward center at the same angle. A cart term shifts the switching boundary with displacement and drift. No future observations or labels are used.

Compare (t,c) = (0,0), (0.1,0), (0.2,0), (0.1,0.04), (0.2,0.04) in that order (seconds and radians per meter). Keep all bin edges, remaining coordinates, and table dimensions fixed. Choose one configuration per algorithm by mean return across development training seeds 11,23,37,53,71 and 30 common reset seeds 910000–910029. Ties favor declaration order. Freeze both choices before training test models.

Retrain baseline and chosen settings on ten new seeds 201–210. Evaluate on 100 shared fresh starts 920000–920099. Report paired mean return differences, 95% percentile bootstrap intervals over training seeds (50,000 draws, RNG seed 422), cap rate, and per-seed scores. The interval conditions on the common starts. The original report experiments remain the comparison of standard discretizations.

## Results

Both methods selected t=0.1 s and c=0.04. The t=0.2 centered candidate also reached 500 on development; the prespecified tie-break selected the first. On ten fresh seeds the baseline averaged 171.54 (SARSA) and 169.386 (Q). Both selected policies averaged 500 on every seed. Paired improvements were 328.46 and 330.614 steps, respectively. This is a comparison of state representations; other training settings were held fixed. The capped endpoint cannot distinguish performance beyond 500 steps.

After the main evaluation, the same saved policies reached the cap on all 100 additional starts 930000–930099 per seed and method. This replay reuses the ten training seeds. The ten development baseline policies exactly matched the earlier 100k-step coarse-grid policies.
