# Learning benchmarks

A collection of reproducible experiments with saved numerical results and
figures. The first three projects share the same public survey dataset and
development/test split; the fourth uses Gymnasium environments.

| Project | Focus | Recorded results |
|---|---|---|
| [Supervised learning](supervised-learning/) | Classifier tuning, learning curves and held-out general-health classification | [Classifier scores](supervised-learning/results/nn/test_metrics.csv) |
| [Neural network optimization](neural-optimization/) | Randomized search, optimizer and regularization comparisons | [Final comparison](neural-optimization/results/final/current_summary.csv) |
| [Unsupervised learning](unsupervised-learning/) | Clustering, dimensionality reduction and downstream prediction | [Representation scores](unsupervised-learning/results/part4/summary.csv) |
| [Reinforcement learning](reinforcement-learning/) | Exact and estimated planning models, tabular control, DQN and Double DQN | [Held-out scores](reinforcement-learning/results/tables/performance.csv), [projected-angle comparison](reinforcement-learning/results/tabular_score/performance.csv) |

Run each project from its own directory using its setup instructions. Notebook
outputs have been cleared for portability; the figures and tables preserve the
recorded results. The saved checkpoints and archived run metadata allow the
original comparisons to be inspected. Path-dependent integrity checks in the
optimization cache were refreshed for the new layout; model weights and
numeric metrics are preserved. Recorded training runs retain their original
source fingerprints and environment metadata.

The code and documentation were developed with AI-assisted editing, debugging,
and implementation. The data source and its license are listed in the
supervised-learning README.
