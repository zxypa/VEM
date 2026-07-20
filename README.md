# VEM: Source-Generator-Guided Video Evidence Modeling

Official evidence-level implementation for the paper **“Source-Generator-Guided Video Evidence Modeling for AI-Generated Video Detection.”**

VEM operates on cached responses from a frozen video evidence extractor. It organizes the cached signals into multi-cue evidence, applies source-balanced and hard-real-aware learning under a leave-one-generator-out (LOGO) protocol, and combines the learned evidence score with a frozen base prior through conservative anchored fusion.

> **Repository scope.** This release contains the VEM evidence-modeling and evaluation code. It does not redistribute benchmark videos, benchmark-specific cached evidence, third-party detector weights, or pretrained backbone weights.

## Highlights

- Frozen-evidence workflow: no video-backbone retraining inside VEM.
- Source-only held-out-generator evaluation.
- Source-balanced and hard-real-aware evidence interpretation.
- Out-of-fold stacking and source-only selection of the fusion strength.
- Balanced AP/AUC evaluation and reproducible table generation.
- CSV inference from a saved fold-specific model bundle.

The public repository name is **VEM-AIGV-Detection**. The internal Python import package remains `metacalib_stal` to preserve the validated research implementation without modifying source code.

## Repository structure

```text
VEM-AIGV-Detection/
├── metacalib_stal/          # Core implementation
├── scripts/                 # Training, evaluation, table, and inference CLIs
├── configs/                 # Reference protocol settings
├── examples/                # Synthetic schema example
├── docs/                    # Data, method, and reproduction notes
├── tests/                   # Unit and smoke tests
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

The YAML files in `configs/` and `examples/` document the reference settings. The current command-line programs use their built-in defaults and explicit CLI arguments; the YAML files are not automatically loaded by the released scripts.

## Installation

Python 3.10 or later is required. The reference release was checked with Python 3.12.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Verify the installation:

```bash
python -m compileall metacalib_stal scripts tests
pytest -q
```

For a Conda environment:

```bash
conda env create -f environment.yml
conda activate vem-aigv-detection
pip install -e .
```

## Input data

VEM consumes one CSV row per video. Required columns are:

- `subset`
- `source_model`
- `filename`
- `label` (`0` for real and `1` for generated)
- `dataset`

The tuple `(subset, source_model, filename)` must uniquely identify each row. Numeric evidence columns are used as model inputs. The preferred cache includes a unit-interval base-prior column such as `conf_safe`, `hrs_mid_005`, or `stall_tail`, together with any additional spatial, temporal, distributional, descriptor, or relation evidence.

See [`docs/DATA_FORMAT.md`](docs/DATA_FORMAT.md) and the fully synthetic [`examples/sample_feature_schema.csv`](examples/sample_feature_schema.csv).

## Main LOGO evaluation

Run all held-out-generator folds:

```bash
python scripts/run_main_logo.py \
  --feature-root /path/to/features \
  --dataset DATASET \
  --output-dir outputs/main \
  --seed 42 \
  --save-models
```

Alternatively, provide a single evidence CSV directly:

```bash
python scripts/run_main_logo.py \
  --evidence-csv /path/to/DATASET_features.csv \
  --output-dir outputs/main \
  --dataset DATASET \
  --seed 42 \
  --save-models
```

Run a single held-out generator by adding:

```bash
--held-out-generator GENERATOR_NAME
```

The command writes:

- `logo_metrics.csv`
- `logo_predictions.csv`
- optional fold-specific model bundles under `models/`

## Balanced evaluation and table generation

```bash
python scripts/evaluate_balanced_logo.py \
  --feature-csv /path/to/DATASET_features.csv \
  --predictions-csv outputs/main/logo_predictions.csv \
  --output-csv outputs/main/balanced.csv \
  --seeds 5

python scripts/generate_main_tables.py \
  --balanced-csv outputs/main/balanced.csv \
  --output-csv outputs/main/main_table.csv
```

The evaluator creates prevalence-controlled real/fake subsets for each held-out generator and seed. The table script reports AP/AUC means and standard deviations.

## Inference with a saved model

```bash
python scripts/run_inference.py \
  --model outputs/main/models/logo_GENERATOR.joblib \
  --evidence-csv /path/to/inference.csv \
  --output-csv outputs/inference.csv
```

The inference CSV must provide the same evidence columns expected by the saved model bundle. A single video can be represented by a one-row CSV.

## Reproducibility

The primary training seed is `42`. Exact numerical reproduction additionally requires the same cached evidence, row identities and ordering, dependency versions, and evaluation seeds. The repository intentionally does not include benchmark media or private/generated caches.

The exact environment used for the release check is recorded in [`requirements-lock.txt`](requirements-lock.txt) and [`docs/REPRODUCTION_CHECK.md`](docs/REPRODUCTION_CHECK.md). The repository is therefore sufficient to inspect and run the VEM evidence-level implementation, while exact paper-table reproduction additionally requires the corresponding cached benchmark evidence.

Legacy internal output identifiers such as `v30_meta` and `stacked_meta` are retained by the unchanged research code. They refer to the released VEM implementation and do not represent a separate public method.

## Citation

Citation metadata is provided in [`CITATION.cff`](CITATION.cff). Until the paper receives final bibliographic information, please cite the manuscript title and this repository.

```bibtex
@article{zhu2026vem,
  title   = {Source-Generator-Guided Video Evidence Modeling for AI-Generated Video Detection},
  author  = {Zhu, Xiangyuan},
  year    = {2026},
  note    = {Manuscript and software repository}
}
```

## License

This project is released under the [MIT License](LICENSE). Third-party datasets, detector implementations, model weights, and cached evidence remain subject to their own licenses and terms.
