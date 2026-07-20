"""Leakage-free out-of-fold stacking."""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from metacalib_stal.calibration import fake_like_scores
from metacalib_stal.models import fit_weighted


class OOFStacker:
    def __init__(self, base_models: dict, seed: int = 42):
        self.base_models = base_models
        self.seed = seed

    def fit(self, x, y, sample_weight=None):
        y = np.asarray(y)
        folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.seed)
        oof = np.zeros((len(y), len(self.base_models)))
        self.fitted_ = []
        for column, (_, template) in enumerate(self.base_models.items()):
            for train, valid in folds.split(x, y):
                weights = sample_weight[train] if sample_weight is not None else None
                model = fit_weighted(template, x.iloc[train], y[train], weights)
                oof[valid, column] = fake_like_scores(model, x.iloc[valid])
            self.fitted_.append(fit_weighted(template, x, y, sample_weight))
        self.meta_ = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=self.seed)
        self.meta_.fit(oof, y, sample_weight=sample_weight)
        return self

    def predict_proba(self, x):
        base = np.column_stack([fake_like_scores(model, x) for model in self.fitted_])
        return self.meta_.predict_proba(base)

