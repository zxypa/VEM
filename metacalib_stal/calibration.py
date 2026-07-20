"""Score conversion and conservative fusion."""
from __future__ import annotations

import numpy as np
from scipy.special import expit


def fake_like_scores(model, matrix) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(matrix)[:, 1], dtype=float)
    return expit(np.asarray(model.decision_function(matrix), dtype=float))


def fuse(meta: np.ndarray, base: np.ndarray, alpha: float) -> np.ndarray:
    return np.clip(alpha * meta + (1.0 - alpha) * base, 0.0, 1.0)

