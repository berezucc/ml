# Reinforcement learning benchmarks

Run the numbered notebooks in order using the Python environment in this folder.
From the benchmark collection, change into `reinforcement-learning/`.

```sh
uv sync --locked
uv run python -m ipykernel install --user --name rl-benchmarks --display-name "RL benchmarks"
```

Select **RL benchmarks** in Jupyter. The notebooks read the included tables and figures.

| Notebook | Contents |
| --- | --- |
| 01_environments | Gymnasium reset and step |
| 02_planning | Blackjack model, CartPole grids, VI/PI convergence and sensitivity |
| 03_tabular_control | SARSA and Q-Learning curves and stability |
| 04_deep_control | DQN and Double DQN on CartPole |
| 05_comparison | Held-out returns, grid comparison, Blackjack policies |

## Reproduce one stage at a time

Use Python 3.11 and uv on Linux or macOS. These commands were exercised on macOS.
Planning and tabular control use five worker processes; DQN uses NumPy on CPU.

```sh
export OPENBLAS_NUM_THREADS=1
uv run --locked python -m rl_benchmarks
uv run --locked python study/planning.py
uv run --locked python study/control.py
uv run --locked python study/deep.py
uv run --locked python study/summarize.py
uv run --locked python study/figures.py
uv run --locked python study/checks.py
uv run --locked python study/tables.py
```

The first three study scripts save per-configuration traces and policies in
`results/study/`. Each can run separately. To inspect the recorded run without
retraining, extract `results/study.zip` into `results/`. The summary step selects
settings using development episodes and evaluates the chosen policies in Gymnasium.
See `docs/protocol.md` for seeds, evaluation, and budgets, and `docs/methods.md`
for settings and output definitions. PNG figures are in `figures/`;
tables and run metadata are in `results/tables/`.

The phase timings in `results/tables/run.json` refer to the archived run.

## Extended CartPole comparison

Run `OPENBLAS_NUM_THREADS=1 uv run --locked python study/extension.py` followed by
`uv run --locked python study/extension_figure.py`. The protocol is in
`docs/cartpole-extension.md`. Per-episode returns, paired differences, policies
and training diagnostics are in `results/extended/`. Notebook 04 includes the
held-out comparison. The original 10k-step outputs are in `results/tables/`.

For the final cross-method CartPole table, run `uv run --locked python study/matched_evaluation.py` after the extension. This evaluates the saved planners on the same 500 starts used by the extended learners.

## Independent DQN replication

Run `OPENBLAS_NUM_THREADS=1 uv run --locked python study/dqn_replication.py`,
then `uv run --locked python study/dqn_diagnostics.py` and
`uv run --locked python study/dqn_replication_figure.py`. The frozen protocol is in
`docs/dqn-replication.md`. The 20 new training seeds use a common evaluation bank;
results and paired bootstrap intervals are in `results/dqn_replication/`.

For a fresh timing record, prefix each Python stage above with `study/measure.py /tmp/rl-run.jsonl`, using a new log path for each reproduction. For example, `uv run --locked python study/measure.py /tmp/rl-run.jsonl study/planning.py`. Each row records command arguments, Git revision, working-tree status, exit status, and wall seconds including worker joins. Sum the seconds for one successful execution of each stage for the serial workflow cost. Setup and interactive notebook time are separate.

## Tabular score follow-up

Run `OPENBLAS_NUM_THREADS=1 uv run --locked python study/tabular_score.py` for the
CartPole state-representation comparison. Development choices are frozen in
`results/tabular_score/selection.json` before training the ten evaluation seeds.
`performance.csv` contains the paired return differences and bootstrap intervals.

Run `uv run --locked python study/replay_tabular.py` to regenerate the additional-start replay and post-hoc fixed-rule comparison from the selected policies. It can read the committed fits.zip directly. For the solver timing comparison, use `OPENBLAS_NUM_THREADS=1 uv run --locked python study/benchmark_pi.py`.

## CartPole VI library check

Run `uv run --locked python study/compare_vi.py` to compare the NumPy/SciPy VI implementation with
`bettermdptools==0.11.0` on the same sampled coarse and fine models, discount
0.97, tolerance 1e-5, and float64 arithmetic. The worker runs separately under
Python 3.12 via uv. Both policies are evaluated in the original project
environment on 100 matched starts for each of five model seeds. The notebook
reads `results/vi_comparison/`. This checks the planner; the binning and
transition estimates are shared. Neither solver uses the library's CartPole wrapper.

## Recorded results

The projected-angle CartPole representation reached 500 steps on every held-out episode for both tabular learners across ten fresh training seeds (1,000 episodes per method). The DQN loss replication found that squared loss improved both target variants on all 20 paired seeds. The difference between the two target variants remained uncertain.
