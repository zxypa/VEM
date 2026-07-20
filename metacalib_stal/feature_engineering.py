"""Leakage-safe row features; identifiers remain reporting-only."""
from __future__ import annotations

import numpy as np
import pandas as pd

META = {"subset", "source_model", "filename", "label", "dataset"}
PRIMARY = [
    "stall_tail", "spatial_tail", "temporal_tail", "spatial_ll_agg",
    "temporal_ll_agg", "stall_score_original", "spatial_score_original",
    "temporal_score_original", "hrs_mid_005", "hrs_q03_eta005",
    "hrs_q05_eta005", "hrs_q10_eta005", "hrs_high_score_gate",
    "hrs_q03_similarity", "hrs_q05_similarity", "hrs_q10_similarity",
    "hrs_safe_001", "hrs_safe_002", "conf_safe", "conf_mid",
    "conf_conservative", "conf_uncertain", "conformal_knn",
    "conformal_mahal", "conformal_copula", "conformal_combined",
    "conformal_hardreal", "d3_score", "d3_second_order_std", "d3_tail", "d3_safe",
    "d3_mid", "d3_conservative", "d3_uncertain", "d3_rankavg", "d3_max",
]


def engineer(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    out = df.copy()
    numeric = out.select_dtypes(include=[np.number]).columns
    out[numeric] = out[numeric].replace([np.inf, -np.inf], np.nan)
    eps = 1e-6
    if {"spatial_tail", "temporal_tail"}.issubset(out):
        s, t = out.spatial_tail.astype(float), out.temporal_tail.astype(float)
        out["branch_abs_diff"] = (s - t).abs()
        out["branch_product"] = s * t
        out["branch_min"] = np.minimum(s, t)
        out["branch_max"] = np.maximum(s, t)
        out["spatial_temporal_ratio"] = s / (t + eps)
        out["temporal_spatial_ratio"] = t / (s + eps)
    score_columns = [column for column in PRIMARY if column in out]
    bounded = [
        column for column in score_columns
        if not column.endswith("_ll_agg") and not column.endswith("_score_original")
        and column != "d3_second_order_std"
    ]
    matrix = out[bounded].astype(float).to_numpy()
    if matrix.shape[1]:
        out["row_mean_score"] = np.nanmean(matrix, axis=1)
        out["row_max_score"] = np.nanmax(matrix, axis=1)
        out["row_min_score"] = np.nanmin(matrix, axis=1)
        out["row_std_score"] = np.nanstd(matrix, axis=1)
        ordered = np.sort(np.where(np.isfinite(matrix), matrix, -np.inf), axis=1)
        out["top2_mean_score"] = np.mean(ordered[:, -min(2, matrix.shape[1]):], axis=1)
        out["top3_mean_score"] = np.mean(ordered[:, -min(3, matrix.shape[1]):], axis=1)
        out["detector_disagreement_std"] = out["row_std_score"]
        out["detector_max_minus_min"] = out["row_max_score"] - out["row_min_score"]
    raw_features = [
        column for column in out.columns
        if column not in META and pd.api.types.is_numeric_dtype(out[column])
        and column not in {"runtime_seconds", "d3_official"}
    ]
    derived = {}
    for column in raw_features:
        values = out[column].astype(float).replace([np.inf, -np.inf], np.nan)
        derived[f"rank_{column}"] = values.rank(method="average", pct=True)
        std = values.std()
        derived[f"z_{column}"] = (
            (values - values.mean()) / (std if std and np.isfinite(std) else 1.0)
        )
    if derived:
        out = pd.concat([out, pd.DataFrame(derived, index=out.index)], axis=1)
    features = [
        column for column in out.columns
        if column not in META and pd.api.types.is_numeric_dtype(out[column])
        and column not in {"runtime_seconds", "d3_official"}
    ]
    out[features] = out[features].replace([np.inf, -np.inf], np.nan)
    return out, features


def common_features(frames: list[pd.DataFrame]) -> list[str]:
    feature_sets = []
    for frame in frames:
        feature_sets.append({
            column for column in frame.columns
            if column not in META and pd.api.types.is_numeric_dtype(frame[column])
        })
    return sorted(set.intersection(*feature_sets))
