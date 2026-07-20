"""Deterministic random fallback and held-out-generator splits."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def random_split(df: pd.DataFrame, seed: int):
    train, test = train_test_split(
        np.arange(len(df)), test_size=0.30, random_state=seed,
        stratify=df["label"].to_numpy(),
    )
    return train, test


def logo_split(df: pd.DataFrame, held_out: str, seed: int = 42):
    real_indices = np.flatnonzero(df["label"].eq(0).to_numpy())
    train_real, test_real = train_test_split(
        real_indices, test_size=0.30, random_state=seed
    )
    fake = df["label"].eq(1).to_numpy()
    held = df["source_model"].eq(held_out).to_numpy()
    train_fake = np.flatnonzero(fake & ~held)
    test_fake = np.flatnonzero(fake & held)
    return np.concatenate([train_real, train_fake]), np.concatenate([test_real, test_fake])


def inner_logo_folds(df: pd.DataFrame, max_generators: int | None = None):
    generators = sorted(df.loc[df.label.eq(1), "source_model"].unique())
    if max_generators and len(generators) > max_generators:
        positions = np.linspace(0, len(generators) - 1, max_generators).round().astype(int)
        generators = [generators[index] for index in positions]
    for generator in generators:
        yield generator, *logo_split(df, generator, seed=17)
