"""Video game earnings regression on the supplied training and test tables."""

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import ROOT

DATA = ROOT / "sales forecasting" / "datasets"
TARGET = "total_earnings"
FEATURES = (
    "critic_rating",
    "is_action",
    "is_exclusive_to_us",
    "is_portable",
    "is_role_playing",
    "is_sequel",
    "is_sports",
    "suitable_for_kids",
    "unit_price",
)


def separate(table):
    """Explicitly select named columns even when their CSV order changes."""
    if table.empty or table.columns.has_duplicates or set(table) != {*FEATURES, TARGET}:
        raise ValueError("Expected nine game features and total_earnings")
    if not np.isfinite(table.to_numpy(dtype=float)).all():
        raise ValueError("Expected finite game data")
    return table.loc[:, list(FEATURES)].astype(float), table[TARGET].astype(float)


def load():
    return tuple(
        separate(pd.read_csv(DATA / f"sales_data_{name}.csv")) for name in ("training", "test")
    )


def export():
    """Write corrected raw splits separately from the archived price-target exports."""
    output = ROOT / "results" / "sales"
    output.mkdir(parents=True, exist_ok=True)
    for name, (features, target) in zip(("train", "test"), load(), strict=True):
        features.to_csv(output / f"X_{name}.csv", index=False)
        target.to_csv(output / f"y_{name}.csv", index=False)


def models():
    return {
        "Median": DummyRegressor(strategy="median"),
        "Ridge": make_pipeline(StandardScaler(), Ridge()),
        "Neural network": TransformedTargetRegressor(
            regressor=make_pipeline(
                StandardScaler(),
                MLPRegressor(
                    hidden_layer_sizes=(150, 64, 32),
                    early_stopping=True,
                    max_iter=500,
                    random_state=42,
                ),
            ),
            transformer=StandardScaler(),
        ),
        "Boosted trees": HistGradientBoostingRegressor(random_state=42, early_stopping=False),
    }


def unseen_mask(train, test):
    """Identify new combinations of features independently of the target."""
    known = set(train.itertuples(index=False, name=None))
    return np.array([row not in known for row in test.itertuples(index=False, name=None)])


def run():
    (x_train, y_train), (x_test, y_test) = load()
    unseen = unseen_mask(x_train, x_test)
    rows = []
    for name, model in models().items():
        predicted = model.fit(x_train, y_train).predict(x_test)
        rows.append(
            {
                "model": name,
                "test_rows": len(y_test),
                "mae": mean_absolute_error(y_test, predicted),
                "unseen_rows": int(unseen.sum()),
                "unseen_mae": mean_absolute_error(y_test[unseen], predicted[unseen])
                if unseen.any()
                else None,
                "rmse": root_mean_squared_error(y_test, predicted),
                "r2": r2_score(y_test, predicted),
            }
        )
    return rows
