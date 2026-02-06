"""
Comprehensive example demonstrating all pairwise operations.

This example shows how to use all the pairwise geospatial operations:
buffer, clip, dissolve, erase, intersect, and integrate.
"""

from pairwise import (
    pairwise_buffer,
    pairwise_clip,
    pairwise_dissolve,
    pairwise_erase,
    pairwise_intersect,
    pairwise_integrate,
    ParallelConfig
)

try:
    import geopandas as gpd
    from shapely.geometry import Point, box, LineString
    import time
    GEOSPATIAL_AVAILABLE = True
except ImportError:
    GEOSPATIAL_AVAILABLE = False
    print("This example requires geopandas and shapely to be installed.")
    print("Install with: pip install geopandas shapely")
    exit(1)


def main():
    print("Pairwise Operations - Comprehensive Example")
    print("=" * 60)
    
    # Configure parallel processing
    config = ParallelConfig(factor=4)
    print(f"\nUsing {config.num_processes} CPU cores for parallel processing\n")
    
    # =========================================================================
    # 1. BUFFER OPERATION
    # =========================================================================
    print("1. BUFFER OPERATION")
    print("-" * 60)
    
    # Create sample points
    points = gpd.GeoDataFrame(geometry=[
        Point(0, 0), Point(2, 2), Point(4, 4)
    ])
    print(f"Created {len(points)} points")
    
    # Buffer the points
    start = time.time()
    buffered = pairwise_buffer(points, distance=1.0, config=config)
    elapsed = time.time() - start
    
    print(f"Buffered {len(buffered)} features in {elapsed:.4f}s")
    print(f"Total buffered area: {buffered.geometry.area.sum():.2f}")
    print()
    
    # =========================================================================
    # 2. CLIP OPERATION
    # =========================================================================
    print("2. CLIP OPERATION")
    print("-" * 60)
    
    # Create features to clip
    features = gpd.GeoDataFrame(geometry=[
        box(0, 0, 3, 3),
        box(2, 2, 5, 5),
        box(4, 0, 7, 3)
    ])
    print(f"Created {len(features)} features to clip")
    
    # Define clip boundary
    clip_boundary = box(0, 0, 4, 4)
    print(f"Clip boundary: {clip_boundary.bounds}")
    
    # Clip the features
    start = time.time()
    clipped = pairwise_clip(features, clip_boundary, config=config)
    elapsed = time.time() - start
    
    print(f"Clipped to {len(clipped)} features in {elapsed:.4f}s")
    print(f"Total clipped area: {clipped.geometry.area.sum():.2f}")
    print()
    
    # =========================================================================
    # 3. DISSOLVE OPERATION
    # =========================================================================
    print("3. DISSOLVE OPERATION")
    print("-" * 60)
    
    # Create features with categories
    categorized = gpd.GeoDataFrame({
        'category': ['A', 'A', 'B', 'B', 'C'],
        'value': [10, 20, 30, 40, 50],
        'geometry': [
            box(0, 0, 1, 1),
            box(1, 0, 2, 1),
            box(0, 1, 1, 2),
            box(1, 1, 2, 2),
            box(2, 0, 3, 2)
        ]
    })
    print(f"Created {len(categorized)} categorized features")
    print(f"Categories: {categorized['category'].unique()}")
    
    # Dissolve by category
    start = time.time()
    dissolved = pairwise_dissolve(categorized, by='category', config=config)
    elapsed = time.time() - start
    
    print(f"Dissolved to {len(dissolved)} features in {elapsed:.4f}s")
    if 'category' in dissolved.columns:
        print(f"Dissolved categories: {sorted(dissolved['category'].unique())}")
    print()
    
    # =========================================================================
    # 4. ERASE OPERATION
    # =========================================================================
    print("4. ERASE OPERATION")
    print("-" * 60)
    
    # Create features and erase areas
    base_features = gpd.GeoDataFrame(geometry=[
        box(0, 0, 5, 5)
    ])
    erase_area = box(1, 1, 3, 3)
    
    print(f"Base features: {len(base_features)}")
    print(f"Erase area: {erase_area.bounds}")
    
    # Erase the area
    start = time.time()
    erased = pairwise_erase(base_features, erase_area, config=config)
    elapsed = time.time() - start
    
    print(f"Erased to {len(erased)} features in {elapsed:.4f}s")
    original_area = base_features.geometry.area.sum()
    erased_area_total = erased.geometry.area.sum()
    print(f"Original area: {original_area:.2f}")
    print(f"Remaining area: {erased_area_total:.2f}")
    print(f"Removed area: {original_area - erased_area_total:.2f}")
    print()
    
    # =========================================================================
    # 5. INTERSECT OPERATION
    # =========================================================================
    print("5. INTERSECT OPERATION")
    print("-" * 60)
    
    # Create two overlapping feature sets
    features1 = gpd.GeoDataFrame(geometry=[
        box(0, 0, 2, 2),
        box(1, 1, 3, 3)
    ])
    features2 = gpd.GeoDataFrame(geometry=[
        box(0.5, 0.5, 1.5, 1.5),
        box(2, 0, 4, 2)
    ])
    
    print(f"Feature set 1: {len(features1)} features")
    print(f"Feature set 2: {len(features2)} features")
    
    # Find intersections
    start = time.time()
    intersections = pairwise_intersect(features1, features2, config=config)
    elapsed = time.time() - start
    
    print(f"Found {len(intersections)} intersections in {elapsed:.4f}s")
    if len(intersections) > 0:
        print(f"Total intersection area: {intersections.geometry.area.sum():.2f}")
    print()
    
    # =========================================================================
    # 6. INTEGRATE OPERATION
    # =========================================================================
    print("6. INTEGRATE OPERATION")
    print("-" * 60)
    
    # Create lines with nearly touching endpoints
    lines = gpd.GeoDataFrame(geometry=[
        LineString([(0, 0), (1, 0), (2, 0)]),
        LineString([(2.001, 0), (3, 0), (4, 0)]),
        LineString([(1, 0.002), (1, 1), (1, 2)])
    ])
    
    print(f"Created {len(lines)} lines with gaps")
    
    # Integrate with tolerance
    tolerance = 0.01
    start = time.time()
    integrated = pairwise_integrate(lines, tolerance=tolerance, config=config)
    elapsed = time.time() - start
    
    print(f"Integrated {len(integrated)} features in {elapsed:.4f}s")
    print(f"Tolerance: {tolerance}")
    print()
    
    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print("✓ Buffer: Created buffer zones around points")
    print("✓ Clip: Extracted features within boundary")
    print("✓ Dissolve: Aggregated features by category")
    print("✓ Erase: Removed overlapping portions")
    print("✓ Intersect: Found geometric intersections")
    print("✓ Integrate: Snapped vertices within tolerance")
    print()
    print("All pairwise operations completed successfully!")
    print("All operations used parallel processing for improved performance.")
    print()


if __name__ == "__main__":
    if GEOSPATIAL_AVAILABLE:
        main()
