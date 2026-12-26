# Architecture and Design

## Overview

Pairwise provides a modular parallel geospatial processing engine inspired by ESRI's pairwise toolset. It separates parallel execution concerns (`config.py`, `core.py`) from geospatial utilities (`utils.py`) and individual vector operations.

## Core Components

### 1. `ParallelConfig` (`pairwise/config.py`)

Manages worker count, execution backend, and parallelization threshold:

- **Worker count (`factor`)**: `None` / `"auto"` (all cores), `0` / `"0%"` (single-process), positive `int`, `float` in `(0, 1]`, or percentage string `"0%"`–`"100%"`. Validated dynamically on assignment.
- **Execution backend (`backend`)**:
  - `"auto"` (default) -> `"threads"` (`ThreadPoolExecutor`). Shapely 2.x / GEOS C routines release the Python GIL, avoiding process spawn and pickle overhead (especially on Windows).
  - `"threads"` -> `concurrent.futures.ThreadPoolExecutor`.
  - `"processes"` -> `multiprocessing.Pool` for pure-Python CPU-bound workloads.
- **Threshold (`min_features`)**: Small datasets below `min_features` run sequentially without pool startup overhead.

### 2. `PairwiseProcessor` (`pairwise/core.py`)

Zero-dependency parallel execution engine:

- **Balanced batching**: Splits `N` items into `min(num_workers, N)` batches via `divmod`, distributing remainders evenly so no tiny tail batch is created.
- **`process_features()`**: Unary batch processing with optional `batch_size`, `merge_function`, and `progress_callback(completed, total)`.
- **`process_pairwise()`**: Binary batch processing against a second dataset (`features2`). In `processes` mode, `features2` is transmitted once per worker via a `Pool(initializer=...)` instead of re-pickled per batch.

### 3. Shared Utilities (`pairwise/utils.py`)

- Input type detection (`GeoDataFrame`, Shapely geometry sequence, generic iterable)
- Active geometry column discovery (`get_geometry_column`)
- Schema- and CRS-preserving empty `GeoDataFrame` creation (`empty_geodataframe_like`)
- CRS mismatch validation (`validate_crs_match`) and geographic-CRS distance warnings (`warn_if_geographic_crs`)
- Geometry-type filtering (`filter_geometry_by_type`) for `keep_geom_type`
- Shapely 2.x `union_all` wrapper (`union_geometries`)

### 4. Geospatial Operations

Every operation uses **module-level picklable worker classes** so it works identically under both `threads` and `processes` backends:

| Module | Operation | Key Technique |
|---|---|---|
| `pairwise/buffer.py` | `pairwise_buffer` | Scalar, column, or sequence distances; optional dissolve & single-sided |
| `pairwise/clip.py` | `pairwise_clip` | `STRtree` / `shapely.prepare` pre-filtering + local intersection |
| `pairwise/dissolve.py` | `pairwise_dissolve` | Pre-grouped parallel dissolve (`by != None`) or map-reduce union (`by=None`) |
| `pairwise/erase.py` | `pairwise_erase` | `STRtree` / `shapely.prepare` fast pass-through for disjoint features |
| `pairwise/intersect.py` | `pairwise_intersect` | `STRtree` candidate lookup + global offset upper-triangle dedup for self-intersect |
| `pairwise/integrate.py` | `pairwise_integrate` | `STRtree` `dwithin` + union-find symmetric XY vertex clustering |
| `pairwise/union.py` | `pairwise_union` | Composes parallel `pairwise_intersect` + symmetric `pairwise_erase` |
| `pairwise/symmetric_difference.py` | `pairwise_symmetric_difference` | Composes parallel `pairwise_erase(A, B)` + `pairwise_erase(B, A)` |
| `pairwise/spatial_join.py` | `pairwise_spatial_join` | Parallel `STRtree` predicate queries (`intersects`, `within`, `dwithin`, etc.) |
| `pairwise/simplify.py` | `pairwise_simplify` | Parallel Douglas-Peucker simplification with `preserve_topology` |

## Testing & CI

- GitHub Actions (`.github/workflows/ci.yml`) runs:
  1. `ruff` linting and `mypy` type checking
  2. Core-only unit tests (zero geospatial dependencies)
  3. Full geospatial + integration + multi-backend equivalence tests across Linux, Windows, and macOS on Python 3.10–3.13
