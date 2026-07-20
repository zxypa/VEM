from __future__ import annotations

import random
from pathlib import Path
import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def require_file(path: str | Path) -> Path:
    value = Path(path)
    if not value.is_file():
        raise FileNotFoundError(f"Required evidence CSV does not exist: {value}")
    return value

