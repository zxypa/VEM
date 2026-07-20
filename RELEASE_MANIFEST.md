# Release manifest

## Release identity

- Repository directory: `VEM-AIGV-Detection`
- Software title: **VEM: Source-Generator-Guided Video Evidence Modeling**
- Manuscript title: **Source-Generator-Guided Video Evidence Modeling for AI-Generated Video Detection**
- Version: `0.1.0`
- License: MIT
- Repository: `https://github.com/zxypa/VEM-AIGV-Detection`

## Scope

The release contains the evidence-level training, LOGO evaluation, balanced AP/AUC evaluation, table-generation, saved-model inference, documentation, synthetic schema example, and tests required to inspect and run the released VEM implementation.

The release does **not** contain benchmark videos, benchmark-specific cached evidence, third-party model code or weights, complete experiment outputs, private logs, checkpoints, paper source files, or submission materials.

## Implementation preservation

The Python and shell source files are preserved exactly from the validated research package. Public-facing documentation and packaging metadata have been updated to the VEM title and repository identity. The internal import package `metacalib_stal` and legacy output labels such as `v30_meta` and `stacked_meta` remain unchanged for compatibility.

## Verification

- Source compilation: PASS
- Unit and smoke tests: PASS
- Editable installation: PASS
- Security audit: PASS
- Reproduction comparison: documented in `docs/REPRODUCTION_CHECK.md`
- Source-code integrity: hashes checked before and after release preparation

`FILES_INCLUDED.txt` records the packaged non-Git file inventory.
