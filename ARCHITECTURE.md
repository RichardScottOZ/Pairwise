# Architecture and Design

## Overview

The Pairwise library implements parallel geospatial processing based on ESRI's pairwise functionality. The design follows a modular architecture with three main components:

## Core Components

### 1. ParallelConfig (`pairwise/config.py`)

**Purpose**: Manages configuration for parallel processing.

**Key Features**:
- Flexible process count specification (auto, integer, percentage)
- Automatic CPU core detection
- Validation and bounds checking

**Design Pattern**: Configuration object with lazy evaluation.

```python
config = ParallelConfig(factor="50%")  # Use 50% of cores
num_processes = config.num_processes   # Calculated on access
```

### 2. PairwiseProcessor (`pairwise/core.py`)

**Purpose**: Core parallel processing engine.

**Key Features**:
- Batch division and processing
- Multiprocessing pool management
- Result merging
- Support for pairwise operations

**Design Pattern**: Strategy pattern for operations, with configurable batching.

**Key Methods**:

- `process_features()`: Process features in parallel batches
  - Divides input into batches
  - Distributes across processes
  - Merges results
  
- `process_pairwise()`: Process operations between two feature sets
  - Useful for overlay operations
  - Batches first set, compares with second
  
**Parallelization Strategy**:

```
Input Features (N items)
         ↓
    Batch Division (batch_size = N / num_processes)
         ↓
    ┌────┴────┬─────────┬─────────┐
    ↓         ↓         ↓         ↓
  Batch 1   Batch 2   Batch 3   Batch 4
    ↓         ↓         ↓         ↓
 Process 1 Process 2 Process 3 Process 4
    ↓         ↓         ↓         ↓
 Result 1  Result 2  Result 3  Result 4
    └────┬────┴─────────┴─────────┘
         ↓
    Merge Results
         ↓
     Final Output
```

### 3. Buffer Operations (`pairwise/buffer.py`)

**Purpose**: Geospatial buffer operations using parallel processing.

**Key Features**:
- Auto-detection of input types (GeoDataFrame, Shapely list)
- Support for buffer parameters (distance, resolution, cap_style)
- Optional dissolve functionality
- Type-preserving outputs

**Design Pattern**: Facade pattern - simple interface wrapping complex parallel operations.

## Multiprocessing Design

### Pickle Compatibility

Python's multiprocessing requires functions and data to be picklable. Key considerations:

1. **Top-level Functions**: Operations must be defined at module level
2. **Wrapper Classes**: Use `_BatchOperationWrapper` for complex operations
3. **Data Serialization**: All batch data must be picklable

### Process Pool Management

- Uses `multiprocessing.Pool` for process management
- Automatic cleanup via context manager
- Configurable process count
- Single-process mode for debugging

## Data Flow

### Example: Buffer Operation

```python
pairwise_buffer(gdf, distance=1.0, config=ParallelConfig(factor=4))
```

1. **Input Processing**:
   - Detect input type (GeoDataFrame)
   - Initialize PairwiseProcessor with config (4 processes)

2. **Batch Creation**:
   - Calculate batch_size = len(gdf) / 4
   - Divide GeoDataFrame into 4 batches

3. **Parallel Execution**:
   - Create 4 worker processes
   - Each process buffers its batch
   - Processes run simultaneously

4. **Result Merging**:
   - Collect buffered batches
   - Concatenate into single GeoDataFrame
   - Optional: Dissolve overlapping buffers

5. **Output**:
   - Return merged GeoDataFrame

## Extension Points

### Adding New Operations

To add a new geospatial operation:

1. **Create operation module** (e.g., `pairwise/clip.py`)
2. **Define batch operation**:
   ```python
   def clip_batch(batch):
       # Process batch
       return result
   ```
3. **Use PairwiseProcessor**:
   ```python
   def pairwise_clip(features, clip_layer, config=None):
       processor = PairwiseProcessor(config)
       return processor.process_features(
           features=features,
           operation=clip_batch,
           merge_function=merge_results
       )
   ```
4. **Export in `__init__.py`**

### Custom Operations

Users can define custom operations:

```python
processor = PairwiseProcessor(ParallelConfig(factor=4))

def my_operation(batch):
    # Your custom logic
    return processed_batch

results = processor.process_features(
    features=data,
    operation=my_operation,
    merge_function=my_merge
)
```

## Performance Considerations

### When Parallel Processing Helps

- **Large datasets**: 1000+ features
- **Complex operations**: Computationally intensive
- **Multi-core systems**: 4+ cores available
- **Independent operations**: No dependencies between features

### When Single Process is Better

- **Small datasets**: < 100 features
- **Simple operations**: Very fast per-feature
- **Limited memory**: Processes duplicate data
- **Debugging**: Easier to trace

### Optimization Strategies

1. **Batch Size**: Tune based on dataset size and operation complexity
2. **Process Count**: Balance between parallelism and overhead
3. **Memory Usage**: Monitor when working with large geometries
4. **I/O Operations**: Minimize file I/O in parallel sections

## Testing Strategy

### Unit Tests

- **Config Tests**: Validate configuration options
- **Core Tests**: Test batch processing, parallelism
- **Buffer Tests**: Verify geospatial operations

### Integration Tests

- **End-to-end**: Complete workflows
- **Performance**: Benchmark parallel speedup
- **Edge Cases**: Empty inputs, single features, large datasets

### Continuous Integration

- Run tests on multiple Python versions (3.7+)
- Test with and without geospatial libraries
- Verify examples run successfully

## Future Enhancements

### Planned Features

1. **Additional Operations**:
   - Pairwise clip
   - Pairwise intersect
   - Pairwise union
   - Pairwise dissolve

2. **Performance Improvements**:
   - Spatial indexing for pairwise operations
   - Chunked processing for very large datasets
   - Dask integration for distributed computing

3. **Monitoring**:
   - Progress callbacks
   - Performance metrics
   - Memory usage tracking

4. **Advanced Configuration**:
   - Custom batch size strategies
   - Adaptive parallelism
   - GPU acceleration (via cuSpatial)

## References

- [ESRI Pairwise Tools](https://pro.arcgis.com/en/pro-app/latest/tool-reference/analysis/an-overview-of-the-pairwise-overlay-toolset.htm)
- [Python Multiprocessing](https://docs.python.org/3/library/multiprocessing.html)
- [GeoPandas Parallelization](https://geopandas.org/en/stable/docs/user_guide/parallel.html)
