#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from metacalib_stal.data import IDENTITY, load_evidence
from metacalib_stal.metrics import ap_auc, balanced_subset

p = argparse.ArgumentParser(description="Same-subset balanced LOGO AP/AUC evaluation")
p.add_argument("--feature-csv", required=True); p.add_argument("--predictions-csv", required=True)
p.add_argument("--output-csv", required=True); p.add_argument("--seeds", type=int, default=5)
a = p.parse_args(); feat = load_evidence(a.feature_csv); pred = pd.read_csv(a.predictions_csv)
required = IDENTITY + ["label", "held_out_generator", "score"]
missing = [c for c in required if c not in pred]
if missing: raise ValueError(f"Prediction CSV missing columns: {missing}")
if "dataset" in pred:
    names = feat["dataset"].dropna().unique()
    if len(names) != 1: raise ValueError("Feature CSV must contain exactly one dataset")
    pred = pred[pred["dataset"].eq(names[0])].copy()
if pred.empty: raise ValueError("Prediction CSV has no rows for the feature dataset")
rows = []
for held, fold in pred.groupby("held_out_generator", sort=True):
    merged = feat.merge(fold[required], on=IDENTITY + ["label"], how="inner")
    if merged.empty: raise ValueError(f"No stable row identities matched for fold {held}")
    for seed in range(a.seeds):
        sample = balanced_subset(merged, ["score"], seed); ap, auc = ap_auc(sample.label, sample.score)
        rows.append({"dataset": sample.dataset.iloc[0], "held_out_generator": held,
                     "seed": seed, "method": "v30_meta", "n_fake": int(sample.label.sum()),
                     "n_real": int(sample.label.eq(0).sum()), "ap": ap, "auc": auc})
out = pd.DataFrame(rows); Path(a.output_csv).parent.mkdir(parents=True, exist_ok=True); out.to_csv(a.output_csv, index=False)
print(out.groupby("dataset")[["ap", "auc"]].mean().to_string())
