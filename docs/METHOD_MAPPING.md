# Method-to-code mapping

| VEM component | File | Class/function |
|---|---|---|
| Cached frozen evidence input | `data.py`, `evidence.py` | `load_evidence`, `construct_evidence` |
| Base-prior selection and anchored fusion | `train_eval.py`, `calibration.py` | `base_score`, `fuse`, `fake_like_scores` |
| Hard-real-aware weighting | `train_eval.py`, `hard_real.py` | `sample_weights`, `hard_real_aware_weights` |
| Distributional, descriptor, and relation evidence | `feature_engineering.py` | `engineer` |
| Source-generator balancing | `train_eval.py`, `source_balancing.py` | `sample_weights` |
| Candidate evidence heads | `models.py` | `registry` |
| Out-of-fold stacked interpreter | `stacking.py` | `OOFStacker` |
| Source-only inner validation and fusion-strength selection | `train_eval.py` | `candidate_specs`, `select_inner`, `ALPHAS` |
| Held-out-generator protocol | `splits.py`, `logo_protocol.py` | `logo_split`, `inner_logo_folds`, `run_logo` |
| Balanced AP/AUC evaluation | `metrics.py`, evaluation CLI | `balanced_subset`, `ap_auc` |
| Saved-model CSV inference | `inference.py` | `predict_csv` |

## Released implementation

The validated full path uses a fixed outer out-of-fold stacker with five base heads: logistic regression, extra trees, histogram gradient boosting, random forest, and an MLP. The stacker uses three out-of-fold splits. Source balancing and continuous hard-real-aware weighting are applied during fitting. Source-only inner validation selects the anchored-fusion coefficient from `[0.3, 0.5, 0.7, 0.9, 1.0]`.

The public method name is **VEM**. Legacy internal identifiers including `stacked_meta`, `hard_real_aware_meta`, and `v30_meta` are preserved in the unchanged source code and output tables solely for compatibility with the validated implementation.

The repository implements the evidence-level procedure used for the release. It expects cached evidence and does not reproduce the upstream frozen detector or video-backbone feature extraction.
