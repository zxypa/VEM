# Data format

VEM consumes one CSV row per video.

## Required metadata columns

| Column | Meaning |
|---|---|
| `subset` | Stable subset or real-source identifier |
| `source_model` | Fake generator label or a consistent marker for real videos |
| `filename` | Stable video identifier within the subset/source |
| `label` | Binary class label: real=`0`, generated=`1` |
| `dataset` | Dataset name used for filtering and reporting |

The tuple `(subset, source_model, filename)` must be unique. LOGO holds out one fake `source_model`, trains on the remaining fake sources together with the training real split, and evaluates on held-out fake samples plus the corresponding test-real split.

## Numeric evidence columns

All numeric columns outside the reserved metadata fields may be used as evidence features. The released implementation recognizes common cached fields for:

- unit-interval base evidence (`conf_safe`, `hrs_mid_005`, or `stall_tail`);
- raw, spatial, and temporal detector responses;
- hard-real evidence;
- distributional or conformal evidence;
- descriptor discrepancy;
- cross-cue relations;
- optional externally prepared DINO-derived or D3-derived evidence.

For final anchored fusion, the implementation selects the first available base-prior column in this order:

1. `conf_safe`
2. `hrs_mid_005`
3. `stall_tail`

The selected values are clipped to `[0,1]`. For the clearest reproducibility, prepare and include the intended unit-interval base-prior column in the cached CSV. If `stall_tail` is absent but `stall_score_original` is available, `construct_evidence` can derive a real-reference tail score for compatibility.

## Evidence construction

`construct_evidence` can:

- merge auxiliary evidence CSVs using the stable identity columns;
- derive a compatible `stall_tail` field from `stall_score_original` when needed;
- create spatial-temporal differences, products, ratios, row summaries, disagreement statistics, ranks, and standardized values;
- write the resulting evidence table to disk.

The repository does not decode videos or run an upstream backbone. Cached evidence must be prepared separately under the relevant upstream licenses.

## Validation

The loader reports explicit errors for missing files or columns, invalid labels, duplicate identities, missing generator information, absent numeric evidence, and impossible balanced subsets.

Recommended filenames are `<dataset>_features.csv`. The file in `examples/sample_feature_schema.csv` contains invented rows and values only.
