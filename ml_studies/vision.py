"""Evaluate a one-pixel translation with and without training augmentation."""

import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC


def shift(images, direction):
    """Translate by one column, cropping and filling with black instead of wrapping."""
    if direction not in (-1, 1):
        raise ValueError("Direction must be -1 or 1")
    shifted = np.zeros_like(images)
    if direction == 1:
        shifted[:, :, 1:] = images[:, :, :-1]
    else:
        shifted[:, :, :-1] = images[:, :, 1:]
    return shifted


def split_data():
    digits = load_digits()
    return train_test_split(
        digits.images / 16, digits.target, test_size=0.25, stratify=digits.target, random_state=42
    )


def run():
    train, test, labels, truth = split_data()
    augmented = np.concatenate([train, shift(train, -1), shift(train, 1)])
    views = {"Original": test, "Left": shift(test, -1), "Right": shift(test, 1)}
    rows = []
    for name, images, y in (
        ("Original training", train, labels),
        ("Augmented training", augmented, np.tile(labels, 3)),
    ):
        model = SVC(C=10, gamma=0.1).fit(images.reshape(len(images), -1), y)
        for view, data in views.items():
            predicted = model.predict(data.reshape(len(data), -1))
            rows.append(
                {
                    "model": name,
                    "view": view,
                    "test_rows": len(truth),
                    "accuracy": accuracy_score(truth, predicted),
                }
            )
    return rows
