# Neural network optimization

## Setup

Run from `neural-optimization` after opening the benchmark collection. The saved run used
Python 3.12.14 on an M2 Max MacBook Pro with 32 GB RAM, CPU only, one thread.
Package versions are pinned in `requirements.txt` and the supervised-learning dependency file.
For example, activate a fresh Python 3.12 virtual environment in this directory. The same environment can be used for the other classification benchmarks.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r ../supervised-learning/requirements.txt
python -m ipykernel install --user --name ml-benchmarks --display-name "ML benchmarks"
python -m unittest discover -s tests -v
```

Inputs are included under `../supervised-learning/data/base`: `sample.csv`,
`development.csv`, `test.csv`, and `settings.json`. Saved folds and classifier model
settings are under `../supervised-learning/results/nn`. Keep these paths intact.

## Notebooks

1. `baseline.ipynb`: data checks and fold-trained SGD references.
2. `ro.ipynb`: RHC, SA, and GA on the output layer.
3. `optimizers.ipynb`: seven optimizers and the fixed-decay AdamW correction.
4. `regularization.ipynb`: single regularizers and combinations using fixed Adam.
5. `comparison.ipynb`: locked test evaluation, final tables, and charts.

Experiment settings, selection, search, and part-specific plots are in the
notebooks. The five shared files in `src` cover data/models, gradient training,
saved artifacts, common plots, and compute checks.

Running notebooks directly verifies saved fits and regenerates summaries and
plots. To retrain the archived study from scratch, use a new run name:

```sh
python reproduce.py --name rerun1
```

The runner executes training before final test scoring, sets `OL_REBUILD=1`,
and writes models, results, charts, and executed notebooks to
`reproductions/rerun1/neural-optimization`. It clears inherited macOS library-path overrides.
The source and environment are recorded with each run. Metric differences are
reported at the end; exact weights can vary across platforms. Reusing an unchanged run
name verifies and loads its completed fits; use a new name after code changes.

## Protocol

The supervised-learning sample, split, preprocessing, and 23-32-32-5 PyTorch backbone are retained.
There are 20,000 rows: 16,000 development and 4,000 held-out test rows.
Preprocessing is fitted separately on each training fold.

Sample seed: 42. Holdout seed: 43. Three-fold stratification seed: 44.
Main fits use seeds 44, 45, and 46 on each fold. RO uses
`10000 + 1000 * fold + seed` for its search. Torch deterministic algorithms are
on. Each final condition has nine fits; scores are averaged, with no ensemble.

SGD references train for 100 epochs at learning rate 0.01 and batch size 128.
RO freezes 1,824 parameters and searches the 165 output-layer parameters using
full-validation cross-entropy. Each main search has 10,000 objective calls.
The optimizer and regularization experiments train all 1,989 parameters, with a 100-epoch cap and batch size 128.
The fixed validation-loss threshold is 1.131. Selection settings are saved in
each part's `selected.json`. `AdamNoBias` in `src/training.py` implements the
uncorrected first and second moments with epsilon outside the square root.

One minibatch backward pass counts as one gradient evaluation. Every RO
objective call counts, including rejected candidates and initialization.
`results/compute_accounting.csv` includes tuning and main runs. Test scoring is
recorded separately in the evaluation tables. Timing scopes are explicit in
`results/final/current_summary.csv`.

## Results

The main notebooks, `results`, and `figures` use the October 18 refresh.
[Chart and table index](figures/README.md) lists the experiment figures.
[Verification](results/verification.json) records the completed checks.

`results/final/current_summary.csv` is the final comparison;
`current_results.csv` contains per-fit scores and `current_per_class.csv`
contains precision, recall, F1, and support. Use `current_*` comparison charts
and `corrected_main_*` optimizer charts. Other optimizer plots preserve the
original small-decay condition for the correction analysis.

Corrected AdamW is post-hoc because it followed the original test evaluation.
This refresh repeats the existing protocol; it does not create an untouched
test set. The historical classification checkpoint remains in `supervised-learning`; the nine optimization
fold references are freshly trained.

The optional longer-training section loads the separate October 17
validation-only replay from `results/optimizers/budget_followup`. Its 47 fits,
settings, provenance, and compute are separate from the archived study.
`reproduce.py` rebuilds the main optimizer, search, and regularization experiments; it does not rerun that archived exploration.

`reproductions/` is ignored by Git and holds local duplicate runs. Backups and
planning notes are outside the repository.

The recorded scores are in [the final comparison](results/final/current_summary.csv). This study uses the same data splits and model architecture across methods to compare objective calls, gradient evaluations, and held-out performance.
