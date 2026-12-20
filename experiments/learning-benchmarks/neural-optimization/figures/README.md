# Charts and tables

Canonical outputs for the October 18 required-study refresh. Corrected AdamW is marked post-hoc.

| Evidence | File |
|---|---|
| Baseline and final test comparison | [current_test_metrics.png](../figures/comparison/current_test_metrics.png) |
| RO objective vs evaluations | [ro_loss_evaluations.png](../figures/ro/ro_loss_evaluations.png) |
| RO objective vs search time | [ro_loss_time.png](../figures/ro/ro_loss_time.png) |
| RO paired changes | [ro_paired_changes.png](../figures/ro/ro_paired_changes.png) |
| Optimizer loss vs updates | [corrected_main_gradient_evals.png](../figures/optimizers/corrected_main_gradient_evals.png) |
| Optimizer loss vs time | [corrected_main_elapsed_seconds.png](../figures/optimizers/corrected_main_elapsed_seconds.png) |
| Both Adam sensitivity grids | [adam_sensitivity.png](../figures/optimizers/adam_sensitivity.png) |
| Optimizer gaps and endpoints | [corrected_main_endpoints.png](../figures/optimizers/corrected_main_endpoints.png) |
| Optimizer threshold counts, time, and steps | [part2_summary.csv](../results/optimizers/part2_summary.csv) |
| Optimizer within-fold seed stability | [part2_stability.csv](../results/optimizers/part2_stability.csv) |
| Regularization loss vs updates | [main_gradient_evals.png](../figures/regularization/main_gradient_evals.png) |
| Regularization loss vs time | [main_elapsed_seconds.png](../figures/regularization/main_elapsed_seconds.png) |
| Regularization gaps and endpoints | [main_endpoints.png](../figures/regularization/main_endpoints.png) |
| Required regularizer sweeps | [single_sweeps.png](../figures/regularization/single_sweeps.png) |
| Regularization paired changes | [paired_changes.png](../figures/regularization/paired_changes.png) |
| Regularization baseline, single, and combination | [part3_summary.csv](../results/regularization/part3_summary.csv) |
| Regularization within-fold seed stability | [part3_stability.csv](../results/regularization/part3_stability.csv) |
| Regularization test class changes | [test_class_changes.png](../figures/regularization/test_class_changes.png) |
| Single-regularizer validation diagnostics | [validation_class_changes.png](../figures/regularization/validation_class_changes.png) |
| Final metric and compute table | [current_summary.csv](../results/final/current_summary.csv) |
| Per-fit final metrics | [current_results.csv](../results/final/current_results.csv) |
| Current per-class precision, recall, and F1 | [current_per_class.csv](../results/final/current_per_class.csv) |
| Current class recall chart | [current_class_recall.png](../figures/comparison/current_class_recall.png) |
| Selected test confusion matrices | [confusion_matrices.png](../figures/comparison/confusion_matrices.png) |
| Whole-study compute accounting | [compute_accounting.csv](../results/compute_accounting.csv) |

The original SL test score is displayed in `comparison.ipynb` from
`../supervised-learning/results/nn/test_metrics.csv`. The comparison plots use the nine fold-trained SGD references.

Optional longer-training evidence is in `../results/optimizers/budget_followup` and has a separate compute ledger.
