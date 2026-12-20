import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SCALE_COLS = ["BMI", "MentHlth", "PhysHlth", "Age", "Education", "Income"]


def load_sample(repo):
    sample = repo / "supervised-learning/data/base/sample.csv"
    df = pd.read_csv(sample, index_col="source_row")
    assert len(df) == 20_000 and df.index.is_unique
    assert not df.isna().any().any()
    return df


def make_preprocessor():
    return ColumnTransformer([
        ("scale", StandardScaler(), SCALE_COLS),
        ("diabetes", OneHotEncoder(categories=[[0, 1, 2]], handle_unknown="ignore",
                                   sparse_output=False), ["Diabetes_012"]),
    ], remainder="passthrough")
