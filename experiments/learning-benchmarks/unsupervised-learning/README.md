# Unsupervised learning and representations

Analyze the same survey sample with k-means, Gaussian mixtures, PCA, ICA,
random projections, and t-SNE. Compare clustering stability and downstream
neural classification with original, reduced, and cluster-augmented features.

## Setup

In the environment used for the neural optimization study, install
`requirements.txt` and select the **ML benchmarks** kernel. Use the data and
saved network references from the two sibling projects.

| Notebook | Experiment |
|---|---|
| `01_clusters.ipynb` | Clustering on original features |
| `02_reduce.ipynb` | PCA, ICA and random projection |
| `03_recluster.ipynb` | Clustering on reduced features |
| `04_dr_nn.ipynb` | Neural networks after reduction |
| `05_cluster_nn.ipynb` | Cluster features and neural networks |
| `06_manifold.ipynb` | PCA and t-SNE neighbourhood comparison |

Run the notebooks in order from this directory. The manifold comparison can
also run separately after the original sample is available. Archived tables
and charts are in `results/` and `figures/`. The downstream network comparisons
use the original development/test split and fixed training configuration.
