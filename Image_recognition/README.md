# Handwritten digit recognition under translation

What happens when the same digit lands one pixel away from the center? This study tests an RBF support vector classifier on the 8 × 8 handwritten digits bundled with scikit-learn.

![Accuracy comparison for original and translated digits.](../images/digits.png)

[Implementation](../ml_studies/vision.py) · [Results](../docs/vision.csv) · [Notebook](../studies.ipynb)

## Protocol

Split 1,797 images into 1,347 training examples and 450 test examples, stratified by digit with seed 42. Divide intensities by 16. Train the first classifier on the original images. For the second, add a left-shifted and right-shifted copy of every training image. Both classifiers use the same kernel, C = 10 and gamma = 0.1.

A one-column translation crops the outgoing edge and fills the new edge with zero. Each evaluation uses the original test identities and labels. These measurements describe horizontal translations of one pixel.

Run `uv run --locked python -m ml_studies vision` from the repository root.
