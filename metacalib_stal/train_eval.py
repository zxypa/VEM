"""Weights, nested selection, evaluation, and fixed variants."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from metacalib_stal.calibration import fake_like_scores, fuse
from metacalib_stal.models import fit_weighted, registry
from metacalib_stal.splits import inner_logo_folds
from metacalib_stal.splits import random_split
from metacalib_stal.stacking import OOFStacker

ALPHAS = (0.3, 0.5, 0.7, 0.9, 1.0)


def sample_weights(df: pd.DataFrame, variant: str, lambda_fp: float = 1.0) -> np.ndarray | None:
    if variant == "plain_meta":
        return None
    weights = np.ones(len(df), dtype=float)
    fake = df.label.eq(1)
    generators = df.loc[fake, "source_model"].unique()
    target_fake_weight = max(1.0, fake.sum() / max(1, len(generators)))
    for generator in generators:
        mask = fake & df.source_model.eq(generator)
        weights[mask.to_numpy()] = target_fake_weight / max(1, mask.sum())
    real = ~fake
    weights[real.to_numpy()] = weights[fake.to_numpy()].sum() / max(1, real.sum())
    if variant in {"hard_real_aware_meta", "stacked_meta"}:
        stall = df.get("stall_tail", pd.Series(0.0, index=df.index)).fillna(0.0).to_numpy()
        weights[real.to_numpy()] *= 1.0 + lambda_fp * stall[real.to_numpy()]
    return weights / np.mean(weights)


def base_score(df: pd.DataFrame) -> np.ndarray:
    for column in ("conf_safe", "hrs_mid_005", "stall_tail"):
        if column in df and df[column].notna().any():
            values = df[column].fillna(df[column].median()).to_numpy(float)
            return np.clip(values, 0.0, 1.0)
    return np.full(len(df), 0.5)


def build_model(name: str, seed: int, fast: bool):
    models = registry(seed, fast)
    if name == "stacking":
        stack_models = registry(seed, True)
        bases = {
            key: stack_models[key]
            for key in ("logistic", "extra_trees", "hist_gb", "random_forest", "mlp")
        }
        return OOFStacker(bases, seed)
    return models[name]


def fit_candidate(name, variant, train, features, seed, lambda_fp=1.0, fast=False):
    weights = sample_weights(train, variant, lambda_fp)
    model = build_model(name, seed, fast)
    if isinstance(model, OOFStacker):
        return model.fit(train[features], train.label.to_numpy(), weights)
    return fit_weighted(model, train[features], train.label.to_numpy(), weights)


def metrics(y, score):
    return float(average_precision_score(y, score)), float(roc_auc_score(y, score))


def candidate_specs(include_full: bool = False):
    # v30 Full fixes the outer candidate to stacking and uses the declared
    # hard-real-aware logistic family solely for source-only alpha validation.
    if include_full:
        return [("stacking", "stacked_meta", 1.0)]
    return [
        ("logistic", "hard_real_aware_meta", 1.0),
    ]


def select_inner(train: pd.DataFrame, features: list[str], seed: int = 42):
    train = train.reset_index(drop=True)
    generators = train.loc[train.label.eq(1), "source_model"].nunique()
    rows = []
    for model_name, variant, lam in candidate_specs(False):
        fold_rows = []
        if generators < 2:
            split_train, split_valid = random_split(train, seed=17)
            folds = [("stratified_fallback", split_train, split_valid)]
        else:
            folds = inner_logo_folds(train, max_generators=2)
        for generator, inner_train_idx, inner_valid_idx in folds:
            inner_train = train.iloc[inner_train_idx]
            inner_valid = train.iloc[inner_valid_idx]
            if len(inner_train) > 6000:
                parts = []
                for _, group in inner_train.groupby(["label", "source_model"]):
                    parts.append(group.sample(min(len(group), 400), random_state=seed))
                inner_train = pd.concat(parts, ignore_index=True)
            model = fit_candidate(model_name, variant, inner_train, features, seed, lam, fast=True)
            meta = fake_like_scores(model, inner_valid[features])
            for alpha in ALPHAS:
                score = fuse(meta, base_score(inner_valid), alpha)
                ap, auc = metrics(inner_valid.label, score)
                fold_rows.append((alpha, generator, ap, auc))
        frame = pd.DataFrame(fold_rows, columns=["alpha", "generator", "ap", "auc"])
        for alpha, group in frame.groupby("alpha"):
            objective = (
                group.ap.mean() - 0.5 * group.ap.std(ddof=0)
                + 0.3 * group.ap.min() + 0.2 * group.auc.mean()
            )
            rows.append({
                "model": model_name, "variant": variant, "lambda_fp": lam,
                "alpha": alpha, "objective": objective,
                "inner_ap": group.ap.mean(), "inner_auc": group.auc.mean(),
            })
    return pd.DataFrame(rows).sort_values("objective", ascending=False).iloc[0]
