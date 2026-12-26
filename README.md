# Pairwise

**Open-source parallel geospatial processing library**

Inspired by ESRI ArcGIS Pro's pairwise toolset, Pairwise accelerates common vector GIS operations across CPU cores using `STRtree` spatial indexing, Shapely 2.x, and configurable thread or process pools.

## Key Features

- **10 Parallel Geospatial Operations**:
  - `pairwise_buffer` — scalar, column-based, or per-feature buffers with optional dissolve and single-sided buffers
  - `pairwise_clip` — `STRtree`-indexed clipping with optional `keep_geom_type`
  - `pairwise_dissolve` — two-stage parallel dissolve by attributes or globally, with `split_multipart`
  - `pairwise_erase` — `STRtree`-indexed difference passing disjoint features straight through
  - `pairwise_intersect` — `STRtree`-indexed pairwise and self-intersection without duplicates
  - `pairwise_integrate` — symmetric XY vertex clustering (`STRtree` + union-find)
  - `pairwise_union` — full geometric union overlay
  - `pairwise_symmetric_difference` — XOR overlay between two layers
  - `pairwise_spatial_join` — parallel `STRtree` spatial joins (`intersects`, `within`, `contains`, `dwithin`, etc.)
  - `pairwise_simplify` — parallel topology-preserving geometry simplification
- **Zero Required Core Dependencies**: Core `PairwiseProcessor` and `ParallelConfig` use only the Python standard library; `geopandas` and `shapely` are optional extras.
- **Threads or Processes**: Defaults to `ThreadPoolExecutor` (fast startup, no pickle overhead, ideal for GEOS C operations that release the GIL), with full picklable `multiprocessing.Pool` support (`backend="processes"`).
- **CRS & Schema Safe**: Validates CRS alignment on binary overlays, warns on geographic CRSs for distance operations, and preserves CRS, custom geometry columns, and schemas even on empty results.
- **Progress Reporting**: Optional `progress_callback(completed, total)` on every operation.

## Installation

```bash
# Core parallel engine only (zero external dependencies)
pip install -e .

# With geospatial support (GeoPandas >= 1.0, Shapely >= 2.0)
pip install -e ".[geo]"

# Full development environment (pytest, coverage, ruff, mypy)
pip install -e ".[geo,dev]"
```

## Quick Start

```python
import geopandas as gpd
from shapely.geometry import LineString, Point, box
from pairwise import (
    ParallelConfig,
    pairwise_buffer,
    pairwise_clip,
    pairwise_dissolve,
    pairwise_erase,
    pairwise_integrate,
    pairwise_intersect,
    pairwise_simplify,
    pairwise_spatial_join,
    pairwise_symmetric_difference,
    pairwise_union,
)

# Configure parallelism (threads by default; backend="processes" also supported)
config = ParallelConfig(factor="75%", backend="threads")

points = gpd.GeoDataFrame(
    {"radius": [0.5, 1.0, 1.5]},
    geometry=[Point(0, 0), Point(2, 2), Point(4, 4)],
    crs="EPSG:3857",
)

# Per-feature buffer distance from a column
buffered = pairwise_buffer(points, distance="radius", config=config)

# Clip keeping only polygon outputs
clipped = pairwise_clip(buffered, box(0, 0, 4, 4), config=config, keep_geom_type=True)

# Erase overlapping areas
erased = pairwise_erase(clipped, box(1, 1, 2, 2), config=config)

# Dissolve, intersect, union, symmetric difference, spatial join, simplify, integrate
dissolved = pairwise_dissolve(erased, split_multipart=True, config=config)
simplified = pairwise_simplify(dissolved, tolerance=0.05, config=config)
```

## Configuration (`ParallelConfig`)

```python
from pairwise import ParallelConfig

ParallelConfig()                                      # All cores, threads backend
ParallelConfig(factor=4)                              # 4 workers
ParallelConfig(factor=0)                              # Single-process (ESRI convention)
ParallelConfig(factor=0.5)                            # 50% of cores
ParallelConfig(factor="75%", backend="processes")     # 75% of cores with multiprocessing
ParallelConfig(factor=4, min_features=500)            # Sequential fallback below 500 features
```

## Custom Operations (`PairwiseProcessor`)

```python
import pandas as pd
from pairwise import PairwiseProcessor, ParallelConfig

def add_area(batch):
    out = batch.copy()
    out["area"] = out.geometry.area
    return out

processor = PairwiseProcessor(ParallelConfig(factor=4))
result = processor.process_features(
    features=gdf,
    operation=add_area,
    merge_function=lambda parts: pd.concat(parts, ignore_index=True),
    progress_callback=lambda done, total: print(f"{done}/{total} batches"),
)
```

> **Note**: When using `backend="processes"`, define `operation` at module level (or as a top-level callable class) so it is picklable.

## Examples & Benchmarks

- [`examples/simple_example.py`](examples/simple_example.py) — core engine with zero geospatial dependencies
- [`examples/basic_buffer.py`](examples/basic_buffer.py) — buffer timing comparisons
- [`examples/all_operations.py`](examples/all_operations.py) — walkthrough of all 10 geospatial operations
- [`examples/advanced_usage.py`](examples/advanced_usage.py) — custom operations with `PairwiseProcessor`
- [`examples/performance_comparison.py`](examples/performance_comparison.py) — single-thread vs threads vs processes vs native GeoPandas benchmarks

## Running Tests

```bash
pytest --cov=pairwise -v
ruff check pairwise tests examples verify.py
mypy pairwise
python verify.py
```

## Requirements

- Python 3.10+
- Optional `[geo]`: `geopandas>=1.0.0`, `shapely>=2.0.0`

## License

MIT License — see [LICENSE](LICENSE) for details.
