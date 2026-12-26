"""
Performance benchmark comparing single-process, threaded, multiprocess,
and native GeoPandas execution across Pairwise operations.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import geopandas as gpd
from shapely.geometry import Point, box

from pairwise import (
    ParallelConfig,
    pairwise_buffer,
    pairwise_clip,
    pairwise_erase,
    pairwise_intersect,
)


def _time_call(label: str, fn: Callable[[], object]) -> tuple[str, float]:
    start = time.perf_counter()
    fn()
    elapsed = time.perf_counter() - start
    return label, elapsed


def main() -> None:
    print("Pairwise Performance Benchmark")
    print("=" * 65)

    n_points = 10_000
    print(f"\nGenerating {n_points:,} sample points...")
    side = int(n_points ** 0.5)
    points = gpd.GeoDataFrame(
        {"id": range(side * side)},
        geometry=[Point(x, y) for x in range(side) for y in range(side)],
        crs="EPSG:3857",
    )

    configs = [
        ("Single-thread (factor=1)", ParallelConfig(factor=1)),
        ("Threads (auto)", ParallelConfig(factor="auto", backend="threads")),
        ("Processes (auto)", ParallelConfig(factor="auto", backend="processes")),
    ]

    # 1. Buffer benchmark
    print(f"\n1. Buffer ({len(points):,} points, quad_segs=32)")
    print("-" * 65)
    _, native_t = _time_call(
        "GeoPandas native .buffer()",
        lambda: points.geometry.buffer(0.8, quad_segs=32),
    )
    print(f"  {'GeoPandas native .buffer()':<30} {native_t:7.3f}s")
    for name, cfg in configs:
        _, t = _time_call(
            name, lambda c=cfg: pairwise_buffer(points, 0.8, config=c, quad_segs=32)
        )
        speedup = native_t / t if t > 0 else float("inf")
        print(f"  {name:<30} {t:7.3f}s  ({speedup:5.2f}x vs native)")

    # Prepare polygons for overlay benchmarks
    polys = pairwise_buffer(points.iloc[:2500], 0.7, quad_segs=16)
    clip_tiles = gpd.GeoDataFrame(
        geometry=[box(x, y, x + 20, y + 20) for x in range(0, 80, 25) for y in range(0, 80, 25)],
        crs="EPSG:3857",
    )

    # 2. Clip benchmark
    print(f"\n2. Clip ({len(polys):,} polygons against {len(clip_tiles)} clip tiles)")
    print("-" * 65)
    _, native_clip_t = _time_call(
        "GeoPandas native gpd.clip()",
        lambda: gpd.clip(polys, clip_tiles),
    )
    print(f"  {'GeoPandas native gpd.clip()':<30} {native_clip_t:7.3f}s")
    for name, cfg in configs[:2]:
        _, t = _time_call(
            name, lambda c=cfg: pairwise_clip(polys, clip_tiles, config=c)
        )
        speedup = native_clip_t / t if t > 0 else float("inf")
        print(f"  {name:<30} {t:7.3f}s  ({speedup:5.2f}x vs native)")

    # 3. Erase benchmark
    print(f"\n3. Erase ({len(polys):,} polygons against {len(clip_tiles)} erase tiles)")
    print("-" * 65)
    for name, cfg in configs[:2]:
        _, t = _time_call(
            name, lambda c=cfg: pairwise_erase(polys, clip_tiles, config=c)
        )
        print(f"  {name:<30} {t:7.3f}s")

    # 4. Intersect benchmark
    print(f"\n4. Intersect ({len(polys):,} polygons x {len(clip_tiles)} tiles)")
    print("-" * 65)
    for name, cfg in configs[:2]:
        _, t = _time_call(
            name, lambda c=cfg: pairwise_intersect(polys, clip_tiles, config=c)
        )
        print(f"  {name:<30} {t:7.3f}s")

    print("\n" + "=" * 65)
    print("Benchmark complete.")


if __name__ == "__main__":
    main()
