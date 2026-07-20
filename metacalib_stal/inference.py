from __future__ import annotations
from pathlib import Path
import joblib
import pandas as pd
from .calibration import fake_like_scores, fuse
from .train_eval import base_score


def predict_csv(model_path: str | Path, evidence_csv: str | Path) -> pd.DataFrame:
    bundle = joblib.load(model_path); frame = pd.read_csv(evidence_csv)
    missing = [c for c in bundle["features"] if c not in frame]
    if missing: raise ValueError(f"Inference evidence is missing model features: {missing[:10]}")
    meta = fake_like_scores(bundle["model"], frame[bundle["features"]])
    frame["meta_score"] = meta
    frame["score"] = fuse(meta, base_score(frame), bundle["alpha"])
    return frame
