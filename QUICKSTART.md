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

### Example 1: Simple Parallel Processing

```python
from pairwise import PairwiseProcessor, ParallelConfig

# Your data
numbers = list(range(1000))

# Define an operation
def square_batch(batch):
    return [x ** 2 for x in batch]

# Process in parallel
processor = PairwiseProcessor(ParallelConfig(factor=4))
results = processor.process_features(
    features=numbers,
    operation=square_batch,
    merge_function=lambda r: [item for sublist in r for item in sublist]
)

print(f"Processed {len(results)} numbers")
```

### Example 2: Geospatial Buffer (Requires geopandas)

```python
from pairwise import pairwise_buffer, ParallelConfig
import geopandas as gpd
from shapely.geometry import Point

# Create some points
points = [Point(i, j) for i in range(10) for j in range(10)]
gdf = gpd.GeoDataFrame(geometry=points)

# Buffer in parallel (uses all cores by default)
buffered = pairwise_buffer(gdf, distance=1.0)

print(f"Buffered {len(buffered)} features")
```

### Example 3: Configure Parallelism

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
```

## Next Steps

1. **Read the README**: [README.md](README.md) - Full feature overview
2. **Study Architecture**: [ARCHITECTURE.md](ARCHITECTURE.md) - How it works
3. **Run Tests**: `python -m unittest discover tests` - Verify installation
4. **Explore Examples**: Check the `examples/` directory
5. **Build Something**: Use the library in your project!

## Common Use Cases

### 1. Processing Large Point Datasets

```python
from pairwise import pairwise_buffer
import geopandas as gpd

# Load large point dataset
points = gpd.read_file("large_points.geojson")

# Buffer in parallel
buffered = pairwise_buffer(points, distance=100)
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
