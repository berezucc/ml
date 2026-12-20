import numpy as np
import pandas as pd
import hashlib
import json
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, precision_recall_fscore_support
)
from torch import nn
from torch.nn.functional import cross_entropy
import torch


SCALE_COLS = ["BMI", "MentHlth", "PhysHlth", "Age", "Education", "Income"]


def load_development(sl):
    path = sl / "data/base/development.csv"
    settings = json.loads((sl / "results/nn/settings.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != settings["development_sha256"]:
        raise ValueError("Development data differ from the SL run.")
    frame = pd.read_csv(path, index_col="source_row")
    folds = pd.read_csv(sl / "results/nn/cv_folds.csv", index_col="source_row")
    assert len(frame) == 16000 and frame.index.is_unique and folds.index.is_unique
    assert set(frame.index) == set(folds.index)
    assert np.isfinite(frame.to_numpy()).all()
    assert set(frame["GenHlth"]) == {1, 2, 3, 4, 5}
    X, y = frame.drop(columns="GenHlth"), frame["GenHlth"].astype(int)
    fold_ids = folds.loc[frame.index, "validation_fold"]
    split = settings["data_settings"]
    cv = StratifiedKFold(split["cv_folds"], shuffle=True, random_state=split["cv_seed"])
    expected = np.empty(len(frame), dtype=int)
    for fold, (_, validation) in enumerate(cv.split(X, y), 1):
        expected[validation] = fold
    np.testing.assert_array_equal(fold_ids.to_numpy(), expected)
    return X, y, fold_ids


def make_preprocessor():
    return ColumnTransformer([
        ("scale", StandardScaler(), SCALE_COLS),
        ("diabetes", OneHotEncoder(categories=[[0, 1, 2]], handle_unknown="ignore",
                                  sparse_output=False), ["Diabetes_012"]),
    ], remainder="passthrough")


def prepare_fold(X, y, fold_ids, fold):
    if fold not in {1, 2, 3}:
        raise ValueError("Fold must be 1, 2, or 3.")
    validation = fold_ids == fold
    preprocessing = make_preprocessor()
    train_values = preprocessing.fit_transform(X.loc[~validation])
    val_values = preprocessing.transform(X.loc[validation])
    assert train_values.shape[1] == val_values.shape[1] == 23
    return {
        "preprocessing": preprocessing,
        "train_X": torch.from_numpy(np.asarray(train_values, dtype=np.float32)),
        "val_X": torch.from_numpy(np.asarray(val_values, dtype=np.float32)),
        "train_y": torch.from_numpy(y.loc[~validation].to_numpy(dtype=np.int64) - 1),
        "val_y": torch.from_numpy(y.loc[validation].to_numpy(dtype=np.int64) - 1),
        "train_ids": X.index[~validation].to_numpy(),
        "val_ids": X.index[validation].to_numpy(),
    }


def make_model(input_size=23):
    return nn.Sequential(
        nn.Linear(input_size, 32), nn.ReLU(),
        nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 5),
    )


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["hidden"] != [32, 32] or checkpoint["labels"] != [1, 2, 3, 4, 5]:
        raise ValueError("Checkpoint does not match the selected SL network.")
    model = make_model(checkpoint["input_size"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


def freeze_head(model):
    model.requires_grad_(False)
    model[-1].requires_grad_(True)
    return model[-1].parameters()


def parameter_counts(model):
    return {
        "total": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "frozen": sum(p.numel() for p in model.parameters() if not p.requires_grad),
    }


def state_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(str((tuple(value.shape), value.dtype)).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def evaluate(model, inputs, targets):
    model.eval()
    logits = model(inputs)
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite model output.")
    predicted = logits.argmax(dim=1).numpy()
    actual = targets.numpy()
    return {
        "loss": cross_entropy(logits, targets).item(),
        "accuracy": accuracy_score(actual, predicted),
        "macro_f1": f1_score(actual, predicted, labels=range(5), average="macro",
                             zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(actual, predicted),
    }


def classification_metrics(logits, targets):
    truth = targets.numpy()
    prediction = logits.argmax(dim=1).numpy()
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, prediction, labels=np.arange(5), zero_division=0)
    metrics = {'test_loss': float(cross_entropy(logits, targets)),
               'test_accuracy': accuracy_score(truth, prediction), 'test_macro_f1': float(f1.mean()),
               'test_balanced_accuracy': balanced_accuracy_score(truth, prediction)}
    classes = pd.DataFrame({'class': np.arange(1, 6), 'precision': precision,
                            'recall': recall, 'f1': f1, 'support': support})
    return metrics, classes, confusion_matrix(truth, prediction, labels=np.arange(5)), prediction + 1
