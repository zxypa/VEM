# Reproduction check

Status: **PASS** at tolerance `1e-6`.

## Main matched-row balanced LOGO results

| Dataset | Reference AP | Release AP | Abs. error | Reference AUC | Release AUC | Abs. error | Pass |
|---|---:|---:|---:|---:|---:|---:|---|
| ComGenVid | 0.945901432629036 | 0.9459014326290361 | 1.11e-16 | 0.8544887543252596 | 0.8544887543252594 | 2.22e-16 | yes |
| GenVideo | 0.8785192095236845 | 0.8785192095236845 | 0 | 0.8807616193359781 | 0.8807616193359781 | 0 | yes |
| VideoFeedback | 0.9225609576322312 | 0.9225609576322313 | 1.11e-16 | 0.8884198844750716 | 0.8884198844750716 | 0 | yes |

The verification used external cached feature tables and reference prediction files maintained outside this repository. No benchmark-specific cache or prediction file is included in the public package.

## Full-path retraining check

One complete held-out-generator fold was retrained from cached evidence with the released five-head out-of-fold stacker. The selected fusion coefficient, inner objective, inner AP, and inner AUC matched the reference values. Final AP differed by `4.687122923119347e-08`, and final AUC differed by `1.1102230246251565e-16`, both within tolerance.

This check validates the extracted training path rather than only the metric reader. Temporary outputs used during verification are not packaged.

## Reference environment

- Python: 3.12
- NumPy: 2.1.3
- pandas: 3.0.3
- scikit-learn: 1.9.0
- SciPy: 1.17.1
- Joblib: 1.5.3
- PyYAML: 6.0.3
- pytest: 9.0.2 (release test runner)

## Release checks

- Editable installation: passed
- Compilation: passed
- Imports: passed
- AP/AUC and balanced-subset tests: passed
- Stable-identity and evidence-construction tests: passed
- Synthetic end-to-end smoke test: passed
