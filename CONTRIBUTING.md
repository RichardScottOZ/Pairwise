# Contributing to Pairwise

Thank you for your interest in contributing to Pairwise!

## Development Setup

```bash
git clone https://github.com/YOUR_USERNAME/Pairwise.git
cd Pairwise
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install -e ".[geo,dev]"
```

## Running Tests & Quality Checks

```bash
# Run full test suite with coverage
pytest --cov=pairwise -v

# Run core-only tests (no geospatial dependencies required)
pytest tests/test_config.py tests/test_core.py -v

# Lint and type-check
ruff check pairwise tests examples verify.py
mypy pairwise

# Smoke verification
python verify.py
```

## Guidelines for New Operations

1. **Picklable workers**: Define batch worker classes or functions at module level so operations work under both `backend="threads"` and `backend="processes"`.
2. **Spatial indexing**: Use Shapely's `STRtree` / `shapely.prepare` for overlay and proximity operations rather than nested Python loops.
3. **CRS & schema safety**: Validate CRS compatibility with `validate_crs_match`, warn on geographic CRSs for distance operations, and preserve CRS and active geometry column names even on empty inputs/outputs.
4. **Tests**: Cover both GeoDataFrames and Shapely geometry lists, verify geometric correctness, check `threads` vs `processes` equivalence, and test empty/edge-case inputs.

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
