"""Raw data loaders.

These functions only READ the files; they apply no cleaning, imputation,
scaling or encoding. Every data-dependent transformation is fitted later,
inside scikit-learn pipelines and only on training data, to avoid leakage.
"""
import pandas as pd

from config import BANK_CSV, HOUSING_CSV


def load_bank() -> pd.DataFrame:
    """Bank Marketing (bank-full.csv). Separator is ';'. Target column: 'y'."""
    return pd.read_csv(BANK_CSV, sep=";")


def load_housing() -> pd.DataFrame:
    """California Housing (Geron 1990 version). Target column: 'median_house_value'."""
    return pd.read_csv(HOUSING_CSV)
