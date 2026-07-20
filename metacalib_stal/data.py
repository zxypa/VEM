from __future__ import annotations

from pathlib import Path
import pandas as pd
from .utils import require_file

IDENTITY = ["subset", "source_model", "filename"]
META = IDENTITY + ["label", "dataset"]


def load_evidence(path: str | Path, dataset: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(require_file(path))
    missing = [c for c in IDENTITY + ["label"] if c not in df]
    if missing:
        raise ValueError(f"Evidence CSV is missing required columns: {missing}")
    if df["source_model"].isna().any():
        raise ValueError("source_model contains missing generator information")
    labels = set(df["label"].dropna().astype(int).unique())
    if not labels <= {0, 1}:
        raise ValueError(f"label must use real=0 and fake=1; found {sorted(labels)}")
    if df.duplicated(IDENTITY).any():
        raise ValueError(f"Stable row identity {IDENTITY} is not unique")
    if "dataset" not in df:
        if not dataset:
            raise ValueError("dataset column is missing; pass --dataset")
        df["dataset"] = dataset
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    excluded = set(META) | {"runtime_seconds", "d3_official"}
    cols = [c for c in df if c not in excluded and pd.api.types.is_numeric_dtype(df[c])]
    if not cols:
        raise ValueError("No numeric evidence features were found")
    return cols

