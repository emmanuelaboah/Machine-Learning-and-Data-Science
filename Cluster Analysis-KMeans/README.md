# Selecting the number of clusters

Using the 150 Iris observations bundled with scikit-learn, compare K-means solutions with two through six clusters. Each model uses all four standardized measurements and ten initializations. The species labels enter only after fitting.

[Experiment](../ml_studies/clustering.py) · [All results](../docs/clustering.csv) · [Notebook](../studies.ipynb)

| Clusters | Silhouette | Mean subsample ARI | Species ARI |
| ---: | ---: | ---: | ---: |
| 2 | 0.582 | 1.000 | 0.568 |
| 3 | 0.460 | 0.925 | 0.620 |

**Silhouette** measures how well each point fits its cluster relative to neighboring clusters. **Adjusted Rand index (ARI)** compares two partitions while accounting for chance.

For stability, refit the scaler and K-means on twenty subsets of 120 rows each. Compare each resulting partition to the full-data partition restricted to the same rows, then average the ARI scores. For external agreement, compare the full partition with the species labels.

The two-cluster partition separates most clearly. The three-cluster partition agrees most closely with the species labels. Run `uv run --locked python -m ml_studies clustering` from the repository root.

The original notebooks remain available as earlier explorations. The current study uses the bundled Iris data without a separate CSV download.
