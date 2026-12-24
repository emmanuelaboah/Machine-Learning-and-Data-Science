# Video game earnings regression

Estimate total game earnings from nine attributes, including critic rating, unit price and release characteristics. The [raw data](datasets/) are credited to Adam Geitgey.

[Experiment](../ml_studies/sales.py) · [Metrics](../docs/sales.csv) · [Notebook](../studies.ipynb)

## How well does each model handle unfamiliar inputs?

On the **102 test rows with unfamiliar inputs**, the neural network has the lowest mean absolute error at 1,991. These rows cover 85 distinct combinations of the nine inputs. The comparison weights each row equally.

The supplied split contains 1,000 training rows and 400 test rows. Of the 400, 298 share all nine input values with a training row and 112 of those also match the earnings. Only the inputs determine which rows count as unfamiliar. The tables have no game identifier.

| Model | Mean absolute error, all 400 | Mean absolute error, 102 rows with new inputs |
| --- | ---: | ---: |
| Training median | 35,504 | 35,703 |
| Ridge regression | 7,550 | 9,535 |
| Neural network | 1,310 | 1,991 |
| Boosted trees | 2,270 | 4,551 |

Errors use the same units as `total_earnings`. The neural network uses three hidden layers of 150, 64 and 32 units with early stopping. The model learns input and target scaling from the training set and converts predictions back to earnings before evaluation.

## Run locally

From the repository root, run `uv run --locked python -m ml_studies sales`. For one held-out prediction, run `uv run --locked python "sales forecasting/prediction_model/predict.py"`.

The original [training](prediction_model/model.py) and [preprocessing](dataset_preprocessing/preprocess_data.py) paths now use the shared local pipeline. The optional preprocessing command writes named earnings targets to `results/sales/`. Historical scaled tables and price-target exports remain separate. The local workflow needs no cloud service.
