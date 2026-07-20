#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metacalib_stal.logo_protocol import run_logo

p = argparse.ArgumentParser(description="Run the v30 Full same-source LOGO training protocol")
p.add_argument("--feature-root"); p.add_argument("--evidence-csv")
p.add_argument("--output-dir", required=True); p.add_argument("--dataset")
p.add_argument("--held-out-generator"); p.add_argument("--seed", type=int, default=42)
p.add_argument("--config"); p.add_argument("--data-root")
p.add_argument("--save-models", action="store_true")
a = p.parse_args()
path = a.evidence_csv or (f"{a.feature_root}/{a.dataset}_features.csv" if a.feature_root and a.dataset else None)
if not path: p.error("provide --evidence-csv, or both --feature-root and --dataset")
out = run_logo(path, a.output_dir, a.dataset, a.held_out_generator, a.seed, a.save_models)
print(out.metrics.to_string(index=False))
