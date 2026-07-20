from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def ap_auc(labels, scores) -> tuple[float, float]:
    y = np.asarray(labels); s = np.asarray(scores, dtype=float)
    mask = np.isfinite(s); y, s = y[mask], s[mask]
    if len(y) == 0 or len(np.unique(y)) != 2:
        raise ValueError("AP/AUC require finite scores and both label classes")
    return float(average_precision_score(y, s)), float(roc_auc_score(y, s))


def balanced_subset(frame: pd.DataFrame, score_columns: list[str], seed: int) -> pd.DataFrame:
    fake, real = frame[frame.label.eq(1)], frame[frame.label.eq(0)]
    if fake.empty or real.empty:
        raise ValueError("Cannot build balanced subset without both real and fake rows")
    n = min(len(fake), len(real))
    real_idx = np.random.default_rng(seed).choice(real.index.to_numpy(), n, replace=False)
    # Preserve the historical v30 rule: retain every held-out fake and sample
    # up to the same number of real rows (all real rows if fewer are available).
    return pd.concat([fake, real.loc[np.sort(real_idx)]], ignore_index=True)
