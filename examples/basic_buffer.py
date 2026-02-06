"""
Basic example of using pairwise_buffer for parallel buffer operations.

This example demonstrates the core functionality of the pairwise library,
showing how to buffer geometries in parallel.
"""

from pairwise import pairwise_buffer, ParallelConfig
import geopandas as gpd
from shapely.geometry import Point
import time


def main():
    print("Pairwise Buffer Example")
    print("=" * 50)
    
    # Create sample point data
    print("\n1. Creating sample point data...")
    points = []
    for i in range(100):
        for j in range(100):
            points.append(Point(i, j))
    
    gdf = gpd.GeoDataFrame(geometry=points)
    print(f"   Created {len(gdf)} points")
    
    # Example 1: Default parallel processing (all cores)
    print("\n2. Buffer with all cores (default)...")
    start = time.time()
    buffered_all = pairwise_buffer(gdf, distance=0.5)
    time_all = time.time() - start
    print(f"   Completed in {time_all:.2f} seconds")
    print(f"   Result: {len(buffered_all)} buffered polygons")
    
    # Example 2: Use specific number of cores
    print("\n3. Buffer with 2 cores...")
    config = ParallelConfig(factor=2)
    start = time.time()
    buffered_2 = pairwise_buffer(gdf, distance=0.5, config=config)
    time_2 = time.time() - start
    print(f"   Completed in {time_2:.2f} seconds")
    print(f"   Result: {len(buffered_2)} buffered polygons")
    
    # Example 3: Use percentage of cores
    print("\n4. Buffer with 50% of cores...")
    config = ParallelConfig(factor=0.5)
    start = time.time()
    buffered_50 = pairwise_buffer(gdf, distance=0.5, config=config)
    time_50 = time.time() - start
    print(f"   Completed in {time_50:.2f} seconds")
    print(f"   Result: {len(buffered_50)} buffered polygons")
    
    # Example 4: Single process (for comparison)
    print("\n5. Buffer with single process...")
    config = ParallelConfig(factor=1)
    start = time.time()
    buffered_1 = pairwise_buffer(gdf, distance=0.5, config=config)
    time_1 = time.time() - start
    print(f"   Completed in {time_1:.2f} seconds")
    print(f"   Result: {len(buffered_1)} buffered polygons")
    
    # Performance comparison
    print("\n" + "=" * 50)
    print("Performance Comparison:")
    print(f"  Single process: {time_1:.2f}s (baseline)")
    print(f"  2 cores:        {time_2:.2f}s ({time_1/time_2:.2f}x faster)")
    print(f"  50% cores:      {time_50:.2f}s ({time_1/time_50:.2f}x faster)")
    print(f"  All cores:      {time_all:.2f}s ({time_1/time_all:.2f}x faster)")
    print("=" * 50)
    
    # Example 5: Buffer with dissolve
    print("\n6. Buffer with dissolve option...")
    small_gdf = gdf.head(10)  # Use smaller dataset for dissolve
    buffered_dissolved = pairwise_buffer(
        small_gdf,
        distance=1.0,
        dissolve=True
    )
    print(f"   Original: {len(small_gdf)} features")
    print(f"   Buffered: {len(buffered_dissolved)} feature(s) after dissolve")
    
    print("\n✓ All examples completed successfully!")


if __name__ == "__main__":
    main()
