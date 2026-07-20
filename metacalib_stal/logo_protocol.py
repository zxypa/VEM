from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import joblib
import pandas as pd
from .calibration import fake_like_scores, fuse
from .data import feature_columns, load_evidence
from .splits import logo_split
from .train_eval import base_score, fit_candidate, metrics, select_inner
from .utils import set_seed


@dataclass
class LogoOutputs:
    metrics: pd.DataFrame
    predictions: pd.DataFrame


def run_logo(evidence_csv: str | Path, output_dir: str | Path, dataset: str | None = None,
             held_out_generator: str | None = None, seed: int = 42,
             save_models: bool = False) -> LogoOutputs:
    set_seed(seed); df = load_evidence(evidence_csv, dataset); features = feature_columns(df)
    generators = sorted(df.loc[df.label.eq(1), "source_model"].unique())
    if held_out_generator:
        if held_out_generator not in generators:
            raise ValueError(f"Unknown held-out generator: {held_out_generator}")
        generators = [held_out_generator]
    rows, preds = [], []
    target = Path(output_dir); target.mkdir(parents=True, exist_ok=True)
    for fold, held_out in enumerate(generators):
        train_idx, test_idx = logo_split(df, held_out)
        train, test = df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].copy()
        if not len(test) or test.label.nunique() != 2:
            raise ValueError(f"Fold {held_out} cannot form a real/fake evaluation subset")
        selected = select_inner(train, features, seed=seed + fold)
        model = fit_candidate("stacking", "stacked_meta", train, features,
                              seed + fold, 1.0, fast=False)
        meta = fake_like_scores(model, test[features])
        score = fuse(meta, base_score(test), float(selected.alpha))
        ap, auc = metrics(test.label, score)
        rows.append({"dataset": str(test.dataset.iloc[0]), "held_out_generator": held_out,
                     "model": "stacking", "variant": "stacked_meta", "lambda_fp": 1.0,
                     "alpha": selected.alpha, "inner_objective": selected.objective,
                     "inner_ap": selected.inner_ap, "inner_auc": selected.inner_auc,
                     "n_train": len(train), "n_test": len(test), "ap": ap, "auc": auc})
        pred = test[["subset", "source_model", "filename", "label", "dataset"]].copy()
        pred["held_out_generator"] = held_out; pred["score"] = score; pred["meta_score"] = meta
        preds.append(pred)
        if save_models:
            (target / "models").mkdir(exist_ok=True)
            joblib.dump({"model": model, "features": features, "alpha": float(selected.alpha)},
                        target / "models" / f"logo_{held_out}.joblib")
    result = LogoOutputs(pd.DataFrame(rows), pd.concat(preds, ignore_index=True))
    result.metrics.to_csv(target / "logo_metrics.csv", index=False)
    result.predictions.to_csv(target / "logo_predictions.csv", index=False)
    return result

