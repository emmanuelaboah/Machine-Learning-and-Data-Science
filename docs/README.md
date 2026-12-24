# Reading the study results

Each table answers a different evaluation question. The [notebook](../studies.ipynb) runs the same four experiments as the [command line](../README.md#reproduce-the-studies). The CSVs contain aggregate results only.

| Table | One row per | What to compare |
| --- | --- | --- |
| [vision.csv](vision.csv) | Training method and test view | Hold the view fixed to measure the effect of augmentation. Hold training fixed to measure sensitivity to a one-pixel shift. |
| [audiobooks.csv](audiobooks.csv) | Probability estimator | Compare Brier scores on the same customers, then check whether ROC AUC and average precision also changed. |
| [sales.csv](sales.csv) | Regression model | Compare `mae` on the full test set with `unseen_mae` on rows with new feature combinations. |
| [clustering.csv](clustering.csv) | Number of clusters | Compare separation, agreement after subsampling and agreement with species labels. |

## Three checks before interpreting a score

**Count the errors.** On the right-shifted digits, the original classifier misses 209 of 450 images and the augmented classifier misses one. On the unshifted images they miss four and five respectively. The [translation study](../Image_recognition/) keeps the test identities fixed.

**Check what stayed constant.** The two audiobook models have identical ROC AUC and average precision to eight decimal places. Their Brier scores differ because calibration changes the probabilities while preserving the ranking in this run. [Calibration protocol](../Business%20Case%20Study/)

**Check the denominator.** The 102 game rows used for `unseen_mae` represent 85 distinct feature combinations. Each row contributes equally, so a repeated combination carries more weight than a single occurrence. [Split analysis](../sales%20forecasting/)

## Regenerate one table

From the repository root, run the following after installing the locked environment.

```sh
uv run --locked python -m ml_studies clustering --output results
```

Compare `results/clustering.csv` with [clustering.csv](clustering.csv). The highest silhouette score occurs at two clusters, while the highest agreement with species labels occurs at three. The [clustering study](../Cluster%20Analysis-KMeans/) explains why the answers differ.
