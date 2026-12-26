"""
Verification script to confirm all pairwise operations are working.

Can be run with or without geospatial libraries installed.
"""

import multiprocessing
import sys


def verify_imports():
    """Verify all modules can be imported."""
    print("Verifying imports...")

    try:
        from pairwise import (  # noqa: F401
            PairwiseProcessor,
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

        print("OK: All imports successful")
        return True
    except ImportError as exc:
        print(f"FAIL: Import failed: {exc}")
        return False


def verify_exports():
    """Verify __all__ exports are complete."""
    print("\nVerifying exports...")

    import pairwise

    expected = {
        "PairwiseProcessor",
        "ParallelConfig",
        "pairwise_buffer",
        "pairwise_clip",
        "pairwise_dissolve",
        "pairwise_erase",
        "pairwise_integrate",
        "pairwise_intersect",
        "pairwise_simplify",
        "pairwise_spatial_join",
        "pairwise_symmetric_difference",
        "pairwise_union",
    }

    actual = set(pairwise.__all__)
    if expected == actual:
        print(f"OK: All {len(expected)} public symbols exported correctly")
        return True

    missing = expected - actual
    extra = actual - expected
    if missing:
        print(f"FAIL: Missing exports: {missing}")
    if extra:
        print(f"FAIL: Unexpected exports: {extra}")
    return False


def verify_config():
    """Verify ParallelConfig options."""
    print("\nVerifying ParallelConfig...")

    from pairwise import ParallelConfig

    try:
        max_cores = multiprocessing.cpu_count()
        assert ParallelConfig().num_processes == max_cores
        assert ParallelConfig(factor=0).num_processes == 1
        assert ParallelConfig(factor=4).num_processes == min(4, max_cores)
        assert ParallelConfig(factor=0.5).num_processes >= 1
        assert ParallelConfig(factor="75%").num_processes >= 1
        assert ParallelConfig(backend="threads").resolved_backend == "threads"
        assert ParallelConfig(backend="processes").resolved_backend == "processes"
        print("OK: ParallelConfig working correctly")
        return True
    except Exception as exc:
        print(f"FAIL: ParallelConfig failed: {exc}")
        return False


def verify_processor():
    """Verify PairwiseProcessor initialization."""
    print("\nVerifying PairwiseProcessor...")

    from pairwise import PairwiseProcessor, ParallelConfig

    try:
        processor = PairwiseProcessor()
        assert processor.config is not None

        processor2 = PairwiseProcessor(ParallelConfig(factor=2))
        assert processor2.config.num_processes == min(2, multiprocessing.cpu_count())
        print("OK: PairwiseProcessor working correctly")
        return True
    except Exception as exc:
        print(f"FAIL: PairwiseProcessor failed: {exc}")
        return False


def verify_geospatial():
    """Verify geospatial operations if geopandas and shapely are installed."""
    print("\nVerifying geospatial operations...")

    try:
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

        cfg = ParallelConfig(factor=2, min_features=1)

        pts = gpd.GeoDataFrame({"d": [0.5, 1.0]}, geometry=[Point(0, 0), Point(3, 0)])
        buffered = pairwise_buffer(pts, distance="d", config=cfg)
        assert len(buffered) == 2 and all(buffered.geometry.is_valid)

        g1 = gpd.GeoDataFrame({"a": [1]}, geometry=[box(0, 0, 2, 2)])
        g2 = gpd.GeoDataFrame({"b": [2]}, geometry=[box(1, 1, 3, 3)])

        assert len(pairwise_clip(g1, g2, config=cfg)) == 1
        assert len(pairwise_erase(g1, g2, config=cfg)) == 1
        assert len(pairwise_intersect(g1, g2, config=cfg)) == 1
        assert len(pairwise_union(g1, g2, config=cfg)) == 3
        assert len(pairwise_symmetric_difference(g1, g2, config=cfg)) == 2
        assert len(pairwise_spatial_join(g1, g2, config=cfg)) == 1
        assert len(pairwise_dissolve(g1, config=cfg)) == 1
        assert len(pairwise_simplify(g1, tolerance=0.01, config=cfg)) == 1

        lines = gpd.GeoDataFrame(
            geometry=[LineString([(0, 0), (1, 0)]), LineString([(1.001, 0), (2, 0)])]
        )
        integrated = pairwise_integrate(lines, tolerance=0.01, config=cfg)
        assert integrated.geometry.iloc[0].distance(integrated.geometry.iloc[1]) == 0.0

        print("OK: All 10 geospatial operations working correctly")
        return True
    except ImportError:
        print("SKIP: Geospatial libraries not installed (core-only mode OK)")
        return True
    except Exception as exc:
        print(f"FAIL: Geospatial operations failed: {exc}")
        return False


def main():
    print("=" * 60)
    print("Pairwise Library Verification")
    print("=" * 60)

    checks = [
        ("Imports", verify_imports()),
        ("Exports", verify_exports()),
        ("Config", verify_config()),
        ("Processor", verify_processor()),
        ("Geospatial", verify_geospatial()),
    ]

    print("\n" + "=" * 60)
    print("Verification Summary")
    print("=" * 60)
    for name, passed in checks:
        print(f"{name:.<30} {'PASS' if passed else 'FAIL'}")

    all_passed = all(passed for _, passed in checks)
    print("=" * 60)
    return all_passed


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
