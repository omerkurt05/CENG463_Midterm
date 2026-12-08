"""Leakage-safe preprocessing for the Bank Marketing classification task.

Design rules
------------
* `engineer()` is a purely row-wise, deterministic recoding step (no statistics are
  learned from data), so it cannot leak information between rows.
* Every step that LEARNS something from data (imputation values, scaling means/stds,
  the list of categories of the one-hot encoder) lives inside `build_preprocessor()`
  and is therefore fitted only on the training data (or the training folds in CV)
  when it is used inside a scikit-learn Pipeline.
* `duration` is excluded from all realistic models: it is only known after the call
  has ended, i.e. after the outcome is already decided (post-outcome information).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, KBinsDiscretizer, OneHotEncoder, StandardScaler

TARGET = "y"
LEAKY_FEATURE = "duration"

# Numeric inputs after engineer() (pdays: -1 replaced by NaN; was_contacted added).
NUMERIC = ["age", "balance", "day", "campaign", "pdays", "previous", "was_contacted"]
# Categorical inputs. 'unknown' in job/education is treated as missing;
# 'unknown' in contact/poutcome is kept as its own category (see Q1a audit).
CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan",
               "contact", "month", "poutcome"]
UNKNOWN_AS_MISSING = ["job", "education"]


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise recoding only (safe to apply anywhere, learns nothing from data)."""
    out = df.copy()
    out["was_contacted"] = (out["pdays"] != -1).astype(int)
    out["pdays"] = out["pdays"].where(out["pdays"] != -1, np.nan)  # sentinel -> missing
    for col in UNKNOWN_AS_MISSING:
        out[col] = out[col].astype(object).where(out[col] != "unknown", np.nan)
    for col in CATEGORICAL:
        out[col] = out[col].astype(object)
    return out


def _engineer_names(transformer, input_features):
    """Output column names of engineer() (needed for get_feature_names_out)."""
    return np.asarray(list(input_features) + ["was_contacted"], dtype=object)


def build_preprocessor(scale_numeric: bool = True,
                       numeric: list[str] | None = None,
                       categorical: list[str] | None = None) -> Pipeline:
    """Return an UNFITTED preprocessing pipeline: engineer -> impute/scale/encode.

    scale_numeric=True  : distance- and gradient-based models (k-NN, logistic regression)
    scale_numeric=False : tree-based models (split thresholds are scale-invariant)
    """
    numeric = NUMERIC if numeric is None else numeric
    categorical = CATEGORICAL if categorical is None else categorical

    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scale", StandardScaler()))

    cat_steps = [
        ("impute", SimpleImputer(strategy="most_frequent", add_indicator=True)),
        # handle_unknown="ignore": a category never seen in training becomes all zeros
        # instead of raising an error. drop="if_binary": yes/no columns and the
        # missing-indicators become a single 0/1 column instead of two redundant ones.
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary",
                                 sparse_output=False)),
    ]

    columns = ColumnTransformer(
        [("num", Pipeline(num_steps), numeric),
         ("cat", Pipeline(cat_steps), categorical)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([("engineer", FunctionTransformer(engineer, feature_names_out=_engineer_names)), ("columns", columns)])


BIN_NUMERIC = ["age", "balance", "day", "campaign", "pdays", "previous"]


def build_binned_preprocessor(n_bins: int = 10) -> Pipeline:
    """Fully binary representation for Bernoulli Naive Bayes.

    Numeric columns are imputed and cut into quantile bins (bin edges learned from
    training data only), then one-hot encoded; categorical columns are one-hot
    encoded as in build_preprocessor(); was_contacted is already 0/1.
    """
    num = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("bin", KBinsDiscretizer(n_bins=n_bins, encode="onehot-dense", strategy="quantile")),
    ])
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent", add_indicator=True)),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False)),
    ])
    columns = ColumnTransformer(
        [("num", num, BIN_NUMERIC), ("flag", "passthrough", ["was_contacted"]),
         ("cat", cat, CATEGORICAL)],
        remainder="drop", verbose_feature_names_out=False,
    )
    return Pipeline([("engineer", FunctionTransformer(engineer, feature_names_out=_engineer_names)),
                     ("columns", columns)])
