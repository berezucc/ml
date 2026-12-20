# Supervised learning

Benchmark four classifiers on five-class self-reported general health using a
20,000-row stratified sample of the public 2015 BRFSS health indicators dataset.
Compare decision trees, k-nearest neighbours, SVMs and neural networks with
stratified cross-validation, tuning, learning curves and held-out evaluation.
The original holdout has 4,000 rows.

## Setup

Use a fresh Python 3.12 virtual environment and install the recorded package versions:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name ml-benchmarks --display-name "ML benchmarks"
```

Start Jupyter here and select **ML benchmarks**.

1. `eda.ipynb` loads the raw dataset and creates the stratified sample,
   development/test split, and settings in `data/base/`.
2. Run `dt.ipynb`, `knn.ipynb`, `svm.ipynb`, and `nn.ipynb` to train and
   compare the classifiers. Reruns replace their saved outputs.

The archived results and plots are in `results/` and `figures/`. For example,
the tuned scikit-learn neural network obtained 0.4582 macro-F1 on the held-out
set. Seeds: sample 42, train/test split 43, cross-validation/model 44.

## Data

The raw CSV is Alex Teboul's [Diabetes Health Indicators Dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset)
(CC0), derived from the 2015 CDC Behavioral Risk Factor Surveillance System
([BRFSS source data](https://www.cdc.gov/brfss/annual_data/annual_2015.html)).
The experiments predict `GenHlth` (general health categories), and
`Diabetes_012` is an input feature. Derived splits keep source row indices
for reproducibility. The neural network outputs are also used in the
optimization and representation-learning benchmarks.
