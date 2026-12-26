# Quick Start Guide

Get started with Pairwise parallel geospatial processing in 5 minutes.

## Installation

```bash
git clone https://github.com/RichardScottOZ/Pairwise.git
cd Pairwise

# Core engine only (no external dependencies)
pip install -e .

# Full geospatial support
pip install -e ".[geo]"

# Development & test tools
pip install -e ".[geo,dev]"
```

## Core Geospatial Operations

### 1. Buffer

```python
import geopandas as gpd
from shapely.geometry import Point
from pairwise import pairwise_buffer

gdf = gpd.GeoDataFrame(
    {"dist": [0.5, 1.0, 1.5]},
    geometry=[Point(0, 0), Point(2, 2), Point(4, 4)],
    crs="EPSG:3857",
)

# Uniform distance
buffered = pairwise_buffer(gdf, distance=1.0)

# Per-feature distance from a column
buffered_var = pairwise_buffer(gdf, distance="dist")
```

### 2. Clip & Erase

```python
from shapely.geometry import box
from pairwise import pairwise_clip, pairwise_erase

study_area = box(0, 0, 3, 3)
clipped = pairwise_clip(buffered, study_area, keep_geom_type=True)
erased = pairwise_erase(clipped, box(1, 1, 2, 2))
```

### 3. Dissolve

```python
from pairwise import pairwise_dissolve

gdf = gpd.GeoDataFrame(
    {
        "category": ["A", "A", "B"],
        "value": [10, 20, 30],
        "geometry": [box(0, 0, 1, 1), box(1, 0, 2, 1), box(0, 1, 1, 2)],
    },
    crs="EPSG:3857",
)
dissolved = pairwise_dissolve(gdf, by="category", aggfunc="sum")
```

### 4. Intersect, Union, & Symmetric Difference

```python
from pairwise import pairwise_intersect, pairwise_union, pairwise_symmetric_difference

g1 = gpd.GeoDataFrame({"a": [1]}, geometry=[box(0, 0, 2, 2)], crs="EPSG:3857")
g2 = gpd.GeoDataFrame({"b": [2]}, geometry=[box(1, 1, 3, 3)], crs="EPSG:3857")

overlaps = pairwise_intersect(g1, g2, keep_geom_type=True)
combined = pairwise_union(g1, g2, keep_geom_type=True)
exclusive = pairwise_symmetric_difference(g1, g2, keep_geom_type=True)
```

### 5. Spatial Join, Integrate, & Simplify

```python
from shapely.geometry import LineString
from pairwise import pairwise_spatial_join, pairwise_integrate, pairwise_simplify

joined = pairwise_spatial_join(gdf, g1, how="left", predicate="intersects")
simplified = pairwise_simplify(buffered, tolerance=0.1)

lines = gpd.GeoDataFrame(
    geometry=[LineString([(0, 0), (1, 0)]), LineString([(1.001, 0), (2, 0)])],
    crs="EPSG:3857",
)
aligned = pairwise_integrate(lines, tolerance=0.01)
```

### 6. Configure Parallelism & Progress

```python
from pairwise import ParallelConfig, pairwise_buffer

config = ParallelConfig(factor="75%", backend="threads", min_features=100)
buffered = pairwise_buffer(
    gdf,
    distance=1.0,
    config=config,
    progress_callback=lambda done, total: print(f"Batch {done}/{total}"),
)
```

### 7. Custom Operations with `PairwiseProcessor`

Define custom operations at module level so they work with both `"threads"` and `"processes"` backends:

```python
import pandas as pd
from pairwise import PairwiseProcessor, ParallelConfig

def compute_centroids(batch):
    out = batch.copy()
    out["geometry"] = out.geometry.centroid
    return out

def merge_frames(results):
    return pd.concat(results, ignore_index=True)

processor = PairwiseProcessor(ParallelConfig(factor=4))
centroids = processor.process_features(gdf, compute_centroids, merge_function=merge_frames)
```

## Run Examples & Verification

```bash
python verify.py
python examples/simple_example.py
python examples/all_operations.py
python examples/performance_comparison.py
```
