# Contributing

Contributions that improve documentation, tests, portability, or compatibility are welcome.

## Development setup

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q
```

## Pull requests

Please:

1. keep benchmark media, model weights, private caches, and generated outputs out of the repository;
2. add or update tests when behavior changes;
3. run `python -m compileall metacalib_stal scripts tests` and `pytest -q`;
4. describe any change that affects input schemas, saved model bundles, or numerical reproducibility;
5. avoid renaming legacy internal identifiers unless backward compatibility is handled explicitly.

By contributing, you agree that your contribution will be licensed under the repository's MIT License.
