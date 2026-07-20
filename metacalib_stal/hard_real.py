from __future__ import annotations
import numpy as np
import pandas as pd
from .train_eval import sample_weights


def hard_real_aware_weights(frame: pd.DataFrame, strength: float = 1.0) -> np.ndarray:
    return sample_weights(frame, "hard_real_aware_meta", strength)

