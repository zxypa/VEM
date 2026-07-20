"""Requested sklearn model registry and weighted fitting."""
from __future__ import annotations

import numpy as np

from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier, RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def registry(seed: int = 42, fast: bool = False):
    trees = 20 if fast else 300
    extra = 30 if fast else 500
    return {
        "logistic": Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=seed)),
        ]),
        "random_forest": Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", RandomForestClassifier(
                n_estimators=trees, min_samples_leaf=3, class_weight="balanced_subsample",
                n_jobs=-1, random_state=seed,
            )),
        ]),
        "extra_trees": Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", ExtraTreesClassifier(
                n_estimators=extra, min_samples_leaf=2, class_weight="balanced",
                n_jobs=-1, random_state=seed,
            )),
        ]),
        "hist_gb": Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", HistGradientBoostingClassifier(
                max_iter=70 if fast else 200, learning_rate=0.04,
                max_leaf_nodes=31, l2_regularization=0.1, random_state=seed,
            )),
        ]),
        "mlp": Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            ("model", MLPClassifier(
                hidden_layer_sizes=(64, 32), early_stopping=True,
                validation_fraction=0.15, max_iter=100 if fast else 250, random_state=seed,
            )),
        ]),
    }


def fit_weighted(model, x, y, weights=None):
    fitted = clone(model)
    if weights is None:
        return fitted.fit(x, y)
    try:
        return fitted.fit(x, y, model__sample_weight=weights)
    except TypeError:
        return fitted.fit(x, y)


def feature_importance(model, feature_names):
    estimator = model.named_steps["model"] if hasattr(model, "named_steps") else model
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
        if len(values) >= len(feature_names):
            return values[: len(feature_names)]
    if hasattr(estimator, "coef_"):
        values = np.abs(np.asarray(estimator.coef_[0], dtype=float))
        if len(values) >= len(feature_names):
            return values[: len(feature_names)]
    return None
