"""Model builders for the Bank Marketing classification study (Q2, Q4, Q5).

Every candidate is a complete scikit-learn Pipeline (preprocessing + estimator), so
preprocessing is always re-fitted inside each CV training fold. Hyperparameters are
plain JSON-serialisable values: tuned settings are saved by Q2/Q4 and re-built
identically in Q5 with `build(name, params)`.
"""
from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from config import SEED
from preprocessing import build_binned_preprocessor, build_preprocessor


def make_dummy() -> Pipeline:
    return Pipeline([("pre", build_preprocessor()),
                     ("clf", DummyClassifier(strategy="most_frequent"))])


def make_logreg(C: float = 1.0, class_weight: str | None = None) -> Pipeline:
    return Pipeline([("pre", build_preprocessor(scale_numeric=True)),
                     ("clf", LogisticRegression(C=C, class_weight=class_weight, max_iter=5000))])


def make_nb(representation: str = "gaussian", smoothing: float = 1e-9) -> Pipeline:
    """representation: 'gaussian' (scaled numeric + one-hot, GaussianNB) or
    'binned-<k>' (k quantile bins + one-hot, BernoulliNB). smoothing is
    var_smoothing for GaussianNB and alpha (Laplace/Lidstone) for BernoulliNB."""
    if representation == "gaussian":
        return Pipeline([("pre", build_preprocessor(scale_numeric=True)),
                         ("clf", GaussianNB(var_smoothing=smoothing))])
    n_bins = int(representation.split("-")[1])
    return Pipeline([("pre", build_binned_preprocessor(n_bins)),
                     ("clf", BernoulliNB(alpha=smoothing))])


def make_knn(n_neighbors: int = 15, weights: str = "uniform") -> Pipeline:
    return Pipeline([("pre", build_preprocessor(scale_numeric=True)),
                     ("clf", KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights))])


def make_tree(criterion: str = "gini", max_depth: int | None = None, min_samples_leaf: int = 1,
              ccp_alpha: float = 0.0, class_weight: str | None = None) -> Pipeline:
    return Pipeline([("pre", build_preprocessor(scale_numeric=False)),
                     ("clf", DecisionTreeClassifier(criterion=criterion, max_depth=max_depth,
                                                    min_samples_leaf=min_samples_leaf,
                                                    ccp_alpha=ccp_alpha, class_weight=class_weight,
                                                    random_state=SEED))])


def make_rf(n_estimators: int = 200, max_depth: int | None = None, max_features="sqrt",
            class_weight: str | None = None, n_jobs: int = 1) -> Pipeline:
    return Pipeline([("pre", build_preprocessor(scale_numeric=False)),
                     ("clf", RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                                    max_features=max_features,
                                                    class_weight=class_weight, n_jobs=n_jobs,
                                                    random_state=SEED))])


def make_ada(n_estimators: int = 100, learning_rate: float = 1.0) -> Pipeline:
    # default weak learner: decision stump (depth-1 tree)
    return Pipeline([("pre", build_preprocessor(scale_numeric=False)),
                     ("clf", AdaBoostClassifier(n_estimators=n_estimators,
                                                learning_rate=learning_rate, random_state=SEED))])


def make_gb(n_estimators: int = 100, learning_rate: float = 0.1, max_depth: int = 3) -> Pipeline:
    return Pipeline([("pre", build_preprocessor(scale_numeric=False)),
                     ("clf", GradientBoostingClassifier(n_estimators=n_estimators,
                                                        learning_rate=learning_rate,
                                                        max_depth=max_depth, random_state=SEED))])


BUILDERS = {
    "dummy": make_dummy, "logreg": make_logreg, "naive_bayes": make_nb, "knn": make_knn,
    "tree": make_tree, "random_forest": make_rf, "adaboost": make_ada, "gradient_boosting": make_gb,
}


def build(name: str, params: dict | None = None) -> Pipeline:
    return BUILDERS[name](**(params or {}))
