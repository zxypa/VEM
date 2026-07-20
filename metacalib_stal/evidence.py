from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from .data import IDENTITY, load_evidence
from .feature_engineering import engineer


def lower_real_tail(values: pd.Series, real_mask: pd.Series) -> np.ndarray:
    reference = np.sort(values[real_mask].astype(float).to_numpy())
    if not len(reference):
        raise ValueError("Cannot construct tail evidence without real reference rows")
    return 1.0 - np.searchsorted(reference, values.astype(float), side="right") / len(reference)


def construct_evidence(base_csv: str | Path, output_csv: str | Path,
                       auxiliary_csvs: list[str | Path] | None = None,
                       dataset: str | None = None) -> tuple[pd.DataFrame, list[str]]:
    frame = load_evidence(base_csv, dataset)
    for path in auxiliary_csvs or []:
        aux = pd.read_csv(path)
        missing = [c for c in IDENTITY if c not in aux]
        if missing:
            raise ValueError(f"Auxiliary evidence {path} lacks identity columns: {missing}")
        added = [c for c in aux if c not in frame and c not in {"label", "dataset"}]
        frame = frame.merge(aux[IDENTITY + added], on=IDENTITY, how="left", validate="one_to_one")
    if "stall_tail" not in frame and "stall_score_original" in frame:
        frame["stall_tail"] = lower_real_tail(frame["stall_score_original"], frame.label.eq(0))
    result, features = engineer(frame)
    target = Path(output_csv); target.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(target, index=False)
    return result, features

