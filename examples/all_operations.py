"""
Comprehensive example demonstrating all 10 pairwise geospatial operations.
"""

import sys
import time

try:
    import geopandas as gpd
    from shapely.geometry import LineString, Point, box
except ImportError:
    print("This example requires geopandas and shapely: pip install -e '.[geo]'")
    sys.exit(1)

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


def main():
    print("Pairwise Operations - Comprehensive Example")
    print("=" * 60)

    config = ParallelConfig(factor=4, backend="threads")
    print(f"\nConfiguration: {config}\n")

    # 1. Buffer (including per-feature distance column)
    points = gpd.GeoDataFrame(
        {"radius": [0.5, 1.0, 1.5]},
        geometry=[Point(0, 0), Point(2, 2), Point(4, 4)],
        crs="EPSG:3857",
    )
    t0 = time.perf_counter()
    buffered = pairwise_buffer(points, distance="radius", config=config)
    print(f"1. Buffer: {len(buffered)} features, area={buffered.geometry.area.sum():.2f} ({time.perf_counter() - t0:.4f}s)")

    # 2. Clip
    features = gpd.GeoDataFrame(
        {"id": [1, 2, 3]},
        geometry=[box(0, 0, 3, 3), box(2, 2, 5, 5), box(4, 0, 7, 3)],
        crs="EPSG:3857",
    )
    clip_boundary = box(0, 0, 4, 4)
    clipped = pairwise_clip(features, clip_boundary, config=config, keep_geom_type=True)
    print(f"2. Clip: {len(clipped)} features, area={clipped.geometry.area.sum():.2f}")

    # 3. Dissolve
    categorized = gpd.GeoDataFrame(
        {
            "category": ["A", "A", "B", "B", "C"],
            "value": [10, 20, 30, 40, 50],
            "geometry": [
                box(0, 0, 1, 1),
                box(1, 0, 2, 1),
                box(0, 1, 1, 2),
                box(1, 1, 2, 2),
                box(2, 0, 3, 2),
            ],
        },
        crs="EPSG:3857",
    )
    dissolved = pairwise_dissolve(categorized, by="category", aggfunc="sum", config=config)
    print(f"3. Dissolve: {len(dissolved)} groups, total value={dissolved['value'].sum()}")

    # 4. Erase
    base = gpd.GeoDataFrame(geometry=[box(0, 0, 5, 5)], crs="EPSG:3857")
    erased = pairwise_erase(base, box(1, 1, 3, 3), config=config)
    print(f"4. Erase: remaining area={erased.geometry.area.sum():.2f} (expected 21.00)")

    # 5. Intersect
    f1 = gpd.GeoDataFrame({"a": [1, 2]}, geometry=[box(0, 0, 2, 2), box(1, 1, 3, 3)], crs="EPSG:3857")
    f2 = gpd.GeoDataFrame({"b": [10, 20]}, geometry=[box(0.5, 0.5, 1.5, 1.5), box(2, 0, 4, 2)], crs="EPSG:3857")
    inter = pairwise_intersect(f1, f2, config=config, keep_geom_type=True)
    print(f"5. Intersect: {len(inter)} intersections, area={inter.geometry.area.sum():.2f}")

    # 6. Integrate
    lines = gpd.GeoDataFrame(
        geometry=[
            LineString([(0, 0), (1, 0), (2, 0)]),
            LineString([(2.001, 0), (3, 0), (4, 0)]),
            LineString([(1, 0.002), (1, 1), (1, 2)]),
        ],
        crs="EPSG:3857",
    )
    integrated = pairwise_integrate(lines, tolerance=0.01, config=config)
    gap = integrated.geometry.iloc[0].distance(integrated.geometry.iloc[1])
    print(f"6. Integrate: {len(integrated)} lines, remaining gap={gap:.6f}")

    # 7. Union
    unioned = pairwise_union(f1.iloc[:1], f2.iloc[:1], config=config, keep_geom_type=True)
    print(f"7. Union: {len(unioned)} overlay parts, total area={unioned.geometry.area.sum():.2f}")

    # 8. Symmetric Difference
    symdiff = pairwise_symmetric_difference(f1.iloc[:1], f2.iloc[:1], config=config, keep_geom_type=True)
    print(f"8. Symmetric Difference: {len(symdiff)} parts, total area={symdiff.geometry.area.sum():.2f}")

    # 9. Spatial Join
    joined = pairwise_spatial_join(points, features, how="left", predicate="intersects", config=config)
    print(f"9. Spatial Join: {len(joined)} joined rows")

    # 10. Simplify
    simplified = pairwise_simplify(buffered, tolerance=0.1, config=config)
    print(f"10. Simplify: {len(simplified)} simplified geometries")

    print("\nAll 10 pairwise operations completed successfully!")


if __name__ == "__main__":
    main()
