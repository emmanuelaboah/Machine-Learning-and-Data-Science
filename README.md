# Applied machine learning studies

A classifier recognizes **446 of 450** handwritten digits. Move each image one pixel to the right and it recognizes only **241**. What would you change first?

![An example digit translated one pixel in each direction. Accuracy on right-shifted digits rises from 53.6% to 99.8% after training augmentation.](images/digits.png)

The second classifier uses the same settings and adds translated copies of the training images. We evaluated both classifiers on the same 450 test examples. On right-shifted inputs the second classifier recognizes **449 of 450** digits. On the original inputs it makes one additional error.

[Run the notebook](studies.ipynb) · [Study code](ml_studies/) · [Results tables](docs/)

## Four evaluation questions

| Study | Question | Finding on these data |
| --- | --- | --- |
| [Handwritten digits](Image_recognition/) | How sensitive is recognition to alignment? | Translation during training recovers most errors on shifted images. |
| [Repeat purchases](Business%20Case%20Study/) | Can ranking stay the same while probabilities improve? | Calibrating on validation data lowers the test Brier score from 0.136 to 0.080. |
| [Video game earnings](sales%20forecasting/) | How does error change for unfamiliar feature combinations? | The neural network has the lowest mean absolute error on the 102 rows with new inputs (1,991). |
| [Iris clustering](Cluster%20Analysis-KMeans/) | What makes a good cluster count? | Two clusters maximize silhouette. Three agree most with species labels. |

![Three comparisons showing purchase calibration, earnings model errors and clustering scores.](images/tabular.png)

## Reproduce the studies

From this checkout with Python 3.12 and uv, run the following commands. The studies use the included audiobook and game tables and two datasets bundled with scikit-learn. After installation, all four run offline.

```sh
uv sync --locked
uv run --locked python -m ml_studies
uv run --locked python -m unittest discover -s tests
```

The full run writes four aggregate CSVs and both figures to `results/`. To run one study, append `vision`, `audiobooks`, `sales` or `clustering` to `python -m ml_studies`. Use `--output` to select another directory.

For the [worked notebook](studies.ipynb), run `uv sync --locked --group notebook` and select the project environment as your notebook kernel. The notebook calls the same functions as the command line. To run it without an editor, use `uv run --locked --group notebook jupyter execute studies.ipynb`.

## Earlier work

The [logistic regression](Logistic%20Regression/), [linear regression](Regression%20Analysis/) and [scikit-learn regression](Regression%20Analysis%20with%20Sklearn/) notebooks retain their original paths. Some use external teaching datasets. The four studies above run independently of those files.
