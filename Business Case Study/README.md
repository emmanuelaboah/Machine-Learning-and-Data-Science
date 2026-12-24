# Predicting repeat audiobook purchases

Can two models rank customers identically and still assign very different probabilities? This study estimates repeat purchases in the next six months using two years of customer activity.

[Code](../ml_studies/audiobooks.py) · [Metrics](../docs/audiobooks.csv) · [Notebook](../studies.ipynb)

## Results

Of the 1,409 held-out customers, 15.9% made a repeat purchase. Calibration moved the mean prediction closer to that rate and reduced individual probability errors.

| Model | Mean probability | Brier score ↓ | Average precision | ROC AUC |
| --- | ---: | ---: | ---: | ---: |
| Balanced logistic regression | 34.9% | 0.1356 | 0.705 | 0.883 |
| After calibration | 16.3% | 0.0795 | 0.705 | 0.883 |

## Method

1. Verify 14,084 distinct customer IDs and remove IDs from the inputs. Split rows into training, validation and test sets with seed 42.
2. Balance the training sample alone, retaining 1,672 rows of each class. Learn scaling statistics from these rows and fit logistic regression.
3. Use the 2,112 validation rows at their sampled prevalence to fit a sigmoid mapping from decision scores to probabilities.
4. Apply both models to the same test rows. Brier score measures the mean squared probability error. Ranking metrics are unchanged here because the fitted mapping preserves order.

This is a random customer split. It evaluates a held-out sample from the same dataset. Run `uv run --locked python -m ml_studies audiobooks` from the repository root.

## Original materials

The [preprocessing notebook](Audiobooks_data_Preprocessing.ipynb), [model notebook](Audiobooks_model.ipynb) and original NPZ exports remain available. The evaluation uses the CSV supplied with the original exercise. The exercise does not identify the original data provider. The optional [export script](prepare.py) writes separate arrays to the ignored `prepared/` folder.
