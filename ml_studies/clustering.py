"""Compare geometry, subsampling stability and external agreement on Iris."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler


def compare(features, labels, *, repeats=20):
    # Use the same subsets for every k. Rescale each subset independently.
    rng = np.random.default_rng(42)
    subsets = [
        rng.choice(len(features), size=int(0.8 * len(features)), replace=False)
        for _ in range(repeats)
    ]
    x = StandardScaler().fit_transform(features)
    rows = []
    for k in range(2, 7):
        reference = KMeans(k, n_init=10, random_state=42).fit_predict(x)
        agreement = []
        for indices in subsets:
            subset = StandardScaler().fit_transform(features[indices])
            fitted = KMeans(k, n_init=10, random_state=42).fit_predict(subset)
            agreement.append(adjusted_rand_score(reference[indices], fitted))
        rows.append(
            {
                "k": k,
                "silhouette": silhouette_score(x, reference),
                "subsample_ari": np.mean(agreement),
                "species_ari": adjusted_rand_score(labels, reference),
            }
        )
    return rows


def run():
    return compare(*load_iris(return_X_y=True))
