# Third-party notices

VEM uses the following Python packages through normal dependency installation:

- NumPy
- pandas
- SciPy
- scikit-learn
- Joblib
- PyYAML
- pytest (testing only)

No source code from these projects is vendored in this repository. Each dependency remains governed by its own upstream license, as distributed with the installed package.

The VEM evidence-level implementation may consume cached responses produced by external detectors, pretrained visual backbones, or benchmark-specific preprocessing pipelines. This repository does not redistribute those external projects, their model weights, their datasets, or their cached benchmark outputs. Users are responsible for obtaining them from the relevant official sources and complying with the corresponding licenses and dataset terms.

The source files under `metacalib_stal/`, `scripts/`, and `tests/` are released as part of this project under the MIT License in the repository root. The internal package name `metacalib_stal` and legacy result identifiers are retained only to preserve compatibility with the validated research implementation.
