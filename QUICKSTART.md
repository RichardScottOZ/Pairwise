# Quick Start Guide

Get started with Pairwise parallel geospatial processing in 5 minutes!

## Installation

### Basic Installation (Core functionality only)

```bash
git clone https://github.com/RichardScottOZ/Pairwise.git
cd Pairwise
pip install -e .
```

### Full Installation (With geospatial support)

```bash
git clone https://github.com/RichardScottOZ/Pairwise.git
cd Pairwise
pip install -e .[geo]
```

### Development Installation (With all tools)

```bash
git clone https://github.com/RichardScottOZ/Pairwise.git
cd Pairwise
pip install -e .[dev,geo]
```

## 5-Minute Tutorial

### Example 1: Buffer Operation

```python
from pairwise import pairwise_buffer
import geopandas as gpd
from shapely.geometry import Point

# Create points
points = [Point(i, j) for i in range(10) for j in range(10)]
gdf = gpd.GeoDataFrame(geometry=points)

# Buffer in parallel (uses all cores by default)
buffered = pairwise_buffer(gdf, distance=1.0)

print(f"Buffered {len(buffered)} features")
```

### Example 2: Clip Operation

```python
from pairwise import pairwise_clip
from shapely.geometry import box

# Clip features to boundary
gdf = gpd.GeoDataFrame(geometry=[box(0,0,3,3), box(2,2,5,5)])
clip_boundary = box(0, 0, 2.5, 2.5)

clipped = pairwise_clip(gdf, clip_boundary)
print(f"Clipped to {len(clipped)} features")
```

### Example 3: Dissolve Operation

```python
from pairwise import pairwise_dissolve

# Create categorized features
gdf = gpd.GeoDataFrame({
    'category': ['A', 'A', 'B'],
    'geometry': [box(0,0,1,1), box(1,0,2,1), box(0,1,1,2)]
})

# Dissolve by category
dissolved = pairwise_dissolve(gdf, by='category')
print(f"Dissolved to {len(dissolved)} features")
```

### Example 4: Intersect Operation

```python
from pairwise import pairwise_intersect

# Find intersections
gdf1 = gpd.GeoDataFrame(geometry=[box(0,0,2,2)])
gdf2 = gpd.GeoDataFrame(geometry=[box(1,1,3,3)])

intersections = pairwise_intersect(gdf1, gdf2)
print(f"Found {len(intersections)} intersections")
```

### Example 5: Erase Operation

```python
from pairwise import pairwise_erase

# Remove overlapping areas
gdf = gpd.GeoDataFrame(geometry=[box(0,0,3,3)])
erase_area = box(1, 1, 2, 2)

erased = pairwise_erase(gdf, erase_area)
print(f"Erased to {len(erased)} features")
```

### Example 6: Integrate Operation

```python
from pairwise import pairwise_integrate
from shapely.geometry import LineString

# Snap vertices within tolerance
lines = gpd.GeoDataFrame(geometry=[
    LineString([(0, 0), (1, 0)]),
    LineString([(1.001, 0), (2, 0)])
])

integrated = pairwise_integrate(lines, tolerance=0.01)
print(f"Integrated {len(integrated)} features")
```

### Configure Parallelism

```python
from pairwise import ParallelConfig

# Use all available cores (default)
config = ParallelConfig()

# Use exactly 4 cores
config = ParallelConfig(factor=4)

# Use 50% of available cores
config = ParallelConfig(factor=0.5)

# Use 75% of available cores
config = ParallelConfig(factor="75%")
```

Pass the config to any operation:
```python
from pairwise import pairwise_buffer, ParallelConfig

config = ParallelConfig(factor=4)
buffered = pairwise_buffer(gdf, distance=1.0, config=config)
```

## Run the Examples

### Without Geospatial Libraries

```bash
python examples/simple_example.py
```

### With Geospatial Libraries

```bash
# Install geopandas first
pip install geopandas shapely

# Run examples
python examples/basic_buffer.py
python examples/advanced_usage.py
python examples/all_operations.py  # NEW: Demonstrates all operations
```

## Next Steps

1. **Read the README**: [README.md](README.md) - Full feature overview
2. **Study Architecture**: [ARCHITECTURE.md](ARCHITECTURE.md) - How it works
3. **Run Tests**: `python -m unittest discover tests` - Verify installation
4. **Explore Examples**: Check the `examples/` directory
5. **Build Something**: Use the library in your project!

## Common Use Cases

### 1. Buffer Analysis

```python
from pairwise import pairwise_buffer
import geopandas as gpd

# Load large point dataset
points = gpd.read_file("large_points.geojson")

# Buffer in parallel
buffered = pairwise_buffer(points, distance=100)
```

### 2. Spatial Clip

```python
from pairwise import pairwise_clip

# Clip features to study area
features = gpd.read_file("features.geojson")
study_area = gpd.read_file("boundary.geojson")

clipped = pairwise_clip(features, study_area)
```

### 3. Feature Aggregation

```python
from pairwise import pairwise_dissolve

# Dissolve by administrative region
parcels = gpd.read_file("parcels.geojson")
dissolved = pairwise_dissolve(parcels, by='district')
```

### 4. Intersection Analysis

```python
from pairwise import pairwise_intersect

# Find overlaps between two datasets
layer1 = gpd.read_file("layer1.geojson")
layer2 = gpd.read_file("layer2.geojson")

overlaps = pairwise_intersect(layer1, layer2)
```

### 5. Topology Cleaning

```python
from pairwise import pairwise_integrate

# Snap nearby vertices
features = gpd.read_file("features.geojson")
cleaned = pairwise_integrate(features, tolerance=0.001)
```

### 2. Custom Geometric Operations

```python
from pairwise import PairwiseProcessor

def custom_operation(batch):
    # Your custom geometry processing
    processed = batch.copy()
    processed['geometry'] = processed.geometry.centroid
    processed['area'] = processed.geometry.area
    return processed

processor = PairwiseProcessor()
results = processor.process_features(
    features=my_geodataframe,
    operation=custom_operation,
    merge_function=lambda r: pd.concat(r)
)
```

### 3. Pairwise Spatial Analysis

```python
from pairwise import PairwiseProcessor

def find_nearby(batch, all_features):
    results = []
    for feature in batch:
        # Find features within distance
        nearby = all_features[
            all_features.distance(feature) < threshold
        ]
        results.append(nearby)
    return results

processor = PairwiseProcessor()
results = processor.process_pairwise(
    features1=my_points,
    features2=my_polygons,
    operation=find_nearby
)
```

## Performance Tips

1. **Use parallel processing for large datasets** (1000+ features)
2. **Tune the number of processes** based on your CPU
3. **Use custom batch sizes** for very large datasets
4. **Profile your operations** to find bottlenecks

## Troubleshooting

### Import Error: No module named 'pairwise'

Make sure you installed the package:
```bash
pip install -e .
```

### Import Error: No module named 'geopandas'

Install geospatial dependencies:
```bash
pip install geopandas shapely
```

### Slow Performance

- Increase the number of processes: `ParallelConfig(factor="100%")`
- Check if your operation is CPU-bound (parallel helps most here)
- For small datasets, single-process may be faster

## Getting Help

- **Documentation**: See [README.md](README.md) and [ARCHITECTURE.md](ARCHITECTURE.md)
- **Examples**: Browse the `examples/` directory
- **Issues**: Report bugs on GitHub
- **Contributing**: See [CONTRIBUTING.md](CONTRIBUTING.md)

## What's Next?

You now know the basics! Explore the examples and documentation to learn more advanced features.

Happy parallel processing! 🚀
