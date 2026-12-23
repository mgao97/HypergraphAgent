# Testing

## Run the suite

```bash
pip install -e ".[dev]"
python -m pytest
```

`pyproject.toml` sets `testpaths = ["tests"]` and `addopts = "-q"`.

## Scope

| File | Covers |
| --- | --- |
| `tests/test_hypergraph_data.py` | data container, incidence matrix, IO |
| `tests/test_compute.py` | classical hypergraph algorithms |
| `tests/test_ml.py` | HGNN training and inference |
| `tests/test_service.py` | session lifecycle and tool execution |
| `tests/test_tool_catalog.py` | tool catalog consistency |
| `tests/test_exports.py` | public exports and the single-source version |

`tests/conftest.py` redirects persisted data to a temporary directory, so the suite does not write into `data/`.

## Coverage

`.coveragerc` configures the measured packages and the report format. `pytest-cov` is not part of the `dev` extra; install it when you need a report:

```bash
pip install pytest-cov
python -m pytest --cov
```

## CI

`.github/workflows/ci.yml` runs on pushes to `main`/`master`, pull requests and manual dispatch: Python 3.10, 3.11 and 3.12, `pip install -e ".[dev]"`, `pytest`, `python -m build` and `twine check dist/*`.

`.github/workflows/publish.yml` publishes to PyPI on `v*` tags or manual dispatch through Trusted Publishing; the PyPI project uses the `pypi` environment and holds no token in the repository.
