"""
Advanced example showing custom operations with PairwiseProcessor.

All custom batch operations are defined at module level so they work
with both ``backend="threads"`` and ``backend="processes"``.
"""

import geopandas as gpd
import pandas as pd
from shapely.geometry import Polygon

from pairwise import PairwiseProcessor, ParallelConfig


def calculate_areas(batch):
    """Calculate areas for a batch of polygons."""
    batch_copy = batch.copy()
    batch_copy["area"] = batch_copy.geometry.area
    return batch_copy


def calculate_centroids(batch):
    """Calculate centroids for a batch of polygons."""
    batch_copy = batch.copy()
    batch_copy["geometry"] = batch_copy.geometry.centroid
    return batch_copy


def find_intersections(batch, all_features):
    """Find intersections between a batch and all features using STRtree."""
    from shapely.strtree import STRtree

    all_geoms = list(all_features.geometry)
    tree = STRtree(all_geoms)
    results = []
    for idx1, row1 in batch.iterrows():
        for cand in tree.query(row1.geometry, predicate="intersects"):
            idx2 = all_features.index[int(cand)]
            if idx1 < idx2:
                intersection = row1.geometry.intersection(all_geoms[int(cand)])
                if not intersection.is_empty:
                    results.append(
                        {"id1": idx1, "id2": idx2, "geometry": intersection}
                    )
    return results


def complex_operation(batch):
    """Perform multiple operations on a batch."""
    batch_copy = batch.copy()
    batch_copy["geometry"] = batch_copy.geometry.buffer(0.5)
    batch_copy["buffered_area"] = batch_copy.geometry.area
    batch_copy["perimeter"] = batch_copy.geometry.length
    batch_copy["compactness"] = (
        batch_copy["buffered_area"] / batch_copy["perimeter"]
    )
    return batch_copy


def simple_buffer(batch):
    """Buffer a batch of geometries by 0.3."""
    batch_copy = batch.copy()
    batch_copy["geometry"] = batch_copy.geometry.buffer(0.3)
    return batch_copy


def concat_gdf(results):
    """Concatenate GeoDataFrame batch results."""
    return pd.concat(results, ignore_index=True)


def flatten_list(results):
    """Flatten list-of-lists batch results."""
    return [item for sublist in results for item in sublist]


def main():
    print("Advanced Pairwise Processing Example")
    print("=" * 50)

    print("\n1. Creating sample geometric data...")
    polygons = [
        Polygon([(i * 2, j * 2), (i * 2 + 1, j * 2), (i * 2 + 1, j * 2 + 1), (i * 2, j * 2 + 1)])
        for i in range(50)
        for j in range(50)
    ]
    gdf = gpd.GeoDataFrame(geometry=polygons)
    print(f"   Created {len(gdf)} polygons")

    config = ParallelConfig(factor=4)
    processor = PairwiseProcessor(config)

    print("\n2. Parallel area calculation...")
    result = processor.process_features(
        features=gdf,
        operation=calculate_areas,
        merge_function=concat_gdf,
    )
    print(f"   Calculated areas for {len(result)} polygons")
    print(f"   Total area: {result['area'].sum():.2f}")

    print("\n3. Parallel centroid calculation...")
    centroids = processor.process_features(
        features=gdf,
        operation=calculate_centroids,
        merge_function=concat_gdf,
    )
    print(f"   First centroid: {centroids.geometry.iloc[0]}")

    print("\n4. Pairwise spatial operations...")
    small_gdf = gdf.head(100)
    intersections = processor.process_pairwise(
        features1=small_gdf,
        features2=small_gdf,
        operation=find_intersections,
        merge_function=flatten_list,
    )
    print(f"   Found {len(intersections)} intersections")

    print("\n5. Complex multi-step operation...")
    complex_result = processor.process_features(
        features=gdf.head(500),
        operation=complex_operation,
        merge_function=concat_gdf,
    )
    print(f"   Mean compactness: {complex_result['compactness'].mean():.4f}")

    print("\n6. Testing custom batch size...")
    result_custom = processor.process_features(
        features=gdf.head(200),
        operation=simple_buffer,
        batch_size=25,
        merge_function=concat_gdf,
    )
    print(f"   Custom batch size (25): {len(result_custom)} features processed")

    print("\nAll advanced examples completed successfully!")


if __name__ == "__main__":
    main()
