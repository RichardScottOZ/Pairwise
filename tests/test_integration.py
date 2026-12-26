"""
Integration tests chaining multiple pairwise geospatial operations
across single-process, threaded, and multiprocess configurations.
"""

import unittest

try:
    import geopandas as gpd
    from shapely.geometry import Point, box

    GEOSPATIAL_AVAILABLE = True
except ImportError:
    GEOSPATIAL_AVAILABLE = False

from pairwise import (
    ParallelConfig,
    pairwise_buffer,
    pairwise_clip,
    pairwise_dissolve,
    pairwise_erase,
    pairwise_intersect,
    pairwise_simplify,
    pairwise_spatial_join,
    pairwise_union,
)


@unittest.skipIf(not GEOSPATIAL_AVAILABLE, "Geospatial libraries not available")
class TestIntegrationWorkflow(unittest.TestCase):
    """End-to-end multi-step GIS workflow tests."""

    def test_buffer_clip_erase_simplify_workflow(self):
        points = gpd.GeoDataFrame(
            {"id": [1, 2, 3]},
            geometry=[Point(0, 0), Point(2, 2), Point(5, 5)],
            crs="EPSG:3857",
        )
        cfg = ParallelConfig(factor=2, backend="threads", min_features=1)

        buffered = pairwise_buffer(points, distance=1.5, config=cfg)
        self.assertEqual(len(buffered), 3)

        study_area = box(0, 0, 3, 3)
        clipped = pairwise_clip(buffered, study_area, config=cfg, keep_geom_type=True)
        self.assertEqual(len(clipped), 2)
        for geom in clipped.geometry:
            self.assertTrue(geom.within(study_area) or geom.covered_by(study_area))

        erased = pairwise_erase(clipped, box(0, 0, 1, 1), config=cfg, keep_geom_type=True)
        self.assertLess(erased.geometry.area.sum(), clipped.geometry.area.sum())

        simplified = pairwise_simplify(erased, tolerance=0.1, config=cfg)
        self.assertEqual(len(simplified), len(erased))
        self.assertTrue(all(simplified.geometry.is_valid))
        self.assertEqual(simplified.crs, points.crs)

    def test_clip_dissolve_spatial_join_workflow(self):
        features = gpd.GeoDataFrame(
            {
                "category": ["A", "A", "B", "B"],
                "val": [10, 20, 30, 40],
                "geometry": [
                    box(0, 0, 1, 1),
                    box(1, 0, 2, 1),
                    box(0, 1, 1, 2),
                    box(5, 5, 6, 6),  # Outside clip
                ],
            },
            crs="EPSG:3857",
        )
        cfg = ParallelConfig(factor=2, backend="processes", min_features=1)

        clipped = pairwise_clip(features, box(0, 0, 3, 3), config=cfg)
        self.assertEqual(len(clipped), 3)

        dissolved = pairwise_dissolve(clipped, by="category", aggfunc="sum", config=cfg)
        self.assertEqual(len(dissolved), 2)

        probe_points = gpd.GeoDataFrame(
            {"pid": [1, 2]},
            geometry=[Point(0.5, 0.5), Point(0.5, 1.5)],
            crs="EPSG:3857",
        )
        joined = pairwise_spatial_join(probe_points, dissolved, predicate="within", config=cfg)
        self.assertEqual(len(joined), 2)
        mapping = dict(zip(joined["pid"], joined["category"], strict=True))
        self.assertEqual(mapping, {1: "A", 2: "B"})

    def test_union_equals_intersect_plus_erases(self):
        g1 = gpd.GeoDataFrame({"a": [1]}, geometry=[box(0, 0, 2, 2)], crs="EPSG:3857")
        g2 = gpd.GeoDataFrame({"b": [2]}, geometry=[box(1, 0, 3, 2)], crs="EPSG:3857")

        inter = pairwise_intersect(g1, g2, keep_geom_type=True)
        e1 = pairwise_erase(g1, g2, keep_geom_type=True)
        e2 = pairwise_erase(g2, g1, keep_geom_type=True)
        union = pairwise_union(g1, g2, keep_geom_type=True)

        self.assertAlmostEqual(
            union.geometry.area.sum(),
            inter.geometry.area.sum() + e1.geometry.area.sum() + e2.geometry.area.sum(),
            places=6,
        )

    def test_progress_callback_in_geospatial_ops(self):
        points = gpd.GeoDataFrame(
            geometry=[Point(i, 0) for i in range(20)], crs="EPSG:3857"
        )
        events = []
        pairwise_buffer(
            points,
            distance=0.5,
            config=ParallelConfig(factor=4, backend="threads", min_features=1),
            progress_callback=lambda done, total: events.append((done, total)),
        )
        self.assertEqual(len(events), 4)
        self.assertEqual(events[-1], (4, 4))


if __name__ == "__main__":
    unittest.main()
