"""Fit and compare four local earnings models on the supplied raw data."""

from pandas import DataFrame

from ml_studies.sales import run

if __name__ == "__main__":
    print(DataFrame(run()).round(4).to_string(index=False))
