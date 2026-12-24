"""Predict earnings for one held-out example without a remote service."""

from ml_studies.sales import load, models

if __name__ == "__main__":
    (train, target), (test, truth) = load()
    estimator = models()["Neural network"].fit(train, target)
    prediction = estimator.predict(test.iloc[:1])[0]
    print(f"Estimated earnings: {prediction:,.0f}   Observed: {truth.iloc[0]:,.0f}")
