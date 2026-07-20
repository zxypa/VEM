# Reproduction

## What this repository reproduces

This repository releases the VEM evidence-level training and evaluation pipeline. Given the corresponding cached evidence tables, it can run held-out-generator training, source-only fusion-strength selection, balanced AP/AUC evaluation, table aggregation, and saved-model inference.

Benchmark videos, third-party detector weights, and benchmark-specific cached evidence are intentionally not included. Exact paper-table reproduction therefore requires the same externally prepared evidence caches used by the manuscript experiments.

## Reference procedure

1. Prepare `<dataset>_features.csv` according to `DATA_FORMAT.md`.
2. Run `scripts/run_main_logo.py` for all held-out generators.
3. Run `scripts/evaluate_balanced_logo.py` with five evaluation seeds.
4. Run `scripts/generate_main_tables.py` to aggregate mean and standard deviation.

The exact command examples are provided in the repository README.

## Determinism

- Outer seed: `42`
- Inner source-only split seed: `17`
- Model seed schedule: outer seed plus fold index
- Balanced evaluation seeds: `0` through `4`

Exact numerical agreement also requires identical row identities and ordering, cached evidence values, dependency versions, and hardware/library behavior. The checked dependency versions are listed in `requirements-lock.txt`.

## Configuration notes

The files under `configs/` and `examples/sample_config.yaml` record the reference settings in a human-readable form. The current released CLIs use explicit arguments and internal defaults; they do not automatically parse these YAML files.
