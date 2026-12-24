"""Create train-only scaling statistics without changing the historical exports."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from . import ROOT

DATA = ROOT / "Business Case Study"


def prepare(data, seed=42):
    if data.ndim != 2 or data.shape[1] < 3 or not np.isfinite(data).all():
        raise ValueError("Expected finite IDs, features and targets")
    if len(np.unique(data[:, 0])) != len(data):
        raise ValueError("Repeated customers need a grouped split")
    if not np.isin(data[:, -1], [0, 1]).all():
        raise ValueError("Targets must be binary")

    rng = np.random.default_rng(seed)
    train, validation, test = np.split(
        rng.permutation(len(data)), [int(0.75 * len(data)), int(0.9 * len(data))]
    )
    groups = [train[data[train, -1] == label] for label in (0, 1)]
    size = min(map(len, groups))
    if not size:
        raise ValueError("Need both classes in training")
    for name, indices in (("validation", validation), ("test", test)):
        if len(np.unique(data[indices, -1])) != 2:
            raise ValueError(f"Need both classes in {name}")
    train = rng.permutation(np.concatenate([group[:size] for group in groups]))
    features = data[:, 1:-1]
    mean = features[train].mean(axis=0)
    scale = features[train].std(axis=0)
    scale[scale == 0] = 1
    splits = {}
    for name, rows in (("train", train), ("validation", validation), ("test", test)):
        splits[name] = ((features[rows] - mean) / scale, data[rows, -1].astype(int))
    return splits, mean, scale


def export():
    splits, mean, scale = prepare(np.loadtxt(DATA / "Audiobooks_dataset.csv", delimiter=","))
    output = DATA / "prepared"
    output.mkdir(exist_ok=True)
    np.savez(output / "scaler.npz", mean=mean, scale=scale)
    for name, (inputs, targets) in splits.items():
        np.savez(output / f"Audiobooks_data_{name}.npz", inputs=inputs, targets=targets)
        print(f"{name}: {len(targets)} rows, {targets.mean():.1%} positive")


def estimate(splits):
    """Learn the decision boundary on balanced training rows, then calibrate once."""
    x_train, y_train = splits["train"]
    x_valid, y_valid = splits["validation"]
    x_test, _ = splits["test"]
    model = LogisticRegression(max_iter=1000).fit(x_train, y_train)
    valid_scores = model.decision_function(x_valid).reshape(-1, 1)
    calibrator = LogisticRegression(max_iter=1000).fit(valid_scores, y_valid)
    test_scores = model.decision_function(x_test).reshape(-1, 1)
    return {
        "Balanced logistic": model.predict_proba(x_test)[:, 1],
        "Calibrated logistic": calibrator.predict_proba(test_scores)[:, 1],
    }


def run():
    splits, _, _ = prepare(np.loadtxt(DATA / "Audiobooks_dataset.csv", delimiter=","))
    _, labels = splits["test"]
    predictions = estimate(splits)
    return [
        {
            "model": name,
            "test_rows": len(labels),
            "observed_rate": labels.mean(),
            "mean_prediction": probabilities.mean(),
            "brier": brier_score_loss(labels, probabilities),
            "average_precision": average_precision_score(labels, probabilities),
            "roc_auc": roc_auc_score(labels, probabilities),
        }
        for name, probabilities in predictions.items()
    ]
