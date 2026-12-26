"""
Comprehensive unit tests for all pairwise geospatial operations:
clip, dissolve, erase, intersect, integrate, union,
symmetric_difference, spatial_join, and simplify.
"""

import unittest
import warnings

try:
    import geopandas as gpd
    from shapely.geometry import LineString, Point, box

    GEOSPATIAL_AVAILABLE = True
except ImportError:
    GEOSPATIAL_AVAILABLE = False

from pairwise import (
    ParallelConfig,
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


def _backends():
    return [
        ParallelConfig(factor=1),
        ParallelConfig(factor=2, backend="threads", min_features=1),
        ParallelConfig(factor=2, backend="processes", min_features=1),
    ]


@unittest.skipIf(not GEOSPATIAL_AVAILABLE, "Geospatial libraries not available")
class TestPairwiseClip(unittest.TestCase):
    def setUp(self):
        self.gdf = gpd.GeoDataFrame(
            {"id": [1, 2, 3]},
            geometry=[box(0, 0, 3, 3), box(2, 2, 5, 5), box(10, 10, 12, 12)],
            crs="EPSG:3857",
        )
        self.clip_geom = box(0, 0, 2.5, 2.5)

    def test_clip_all_backends_and_exact_area(self):
        # box(0,0,3,3) clipped to (0,0,2.5,2.5) -> area 6.25
        # box(2,2,5,5) clipped to (0,0,2.5,2.5) -> area 0.25
        # box(10,10,12,12) -> excluded
        for cfg in _backends():
            with self.subTest(cfg=cfg):
                result = pairwise_clip(self.gdf, self.clip_geom, config=cfg)
                self.assertEqual(len(result), 2)
                self.assertEqual(result.crs, self.gdf.crs)
                self.assertAlmostEqual(result.geometry.area.sum(), 6.5, places=6)

    def test_clip_multi_polygon_and_keep_geom_type(self):
        # Touching boundary of box(0,0,2,2) and box(2,0,4,2) yields a LineString sliver if not filtered
        poly = gpd.GeoDataFrame(geometry=[box(0, 0, 2, 2)], crs="EPSG:3857")
        touching_clip = gpd.GeoDataFrame(geometry=[box(2, 0, 4, 2)], crs="EPSG:3857")
        filtered = pairwise_clip(poly, touching_clip, keep_geom_type=True)
        self.assertEqual(len(filtered), 0)
        self.assertEqual(filtered.crs, poly.crs)

        multi_clip = gpd.GeoDataFrame(
            geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)], crs="EPSG:3857"
        )
        clipped = pairwise_clip(poly, multi_clip)
        self.assertAlmostEqual(clipped.geometry.area.sum(), 2.0, places=6)

    def test_clip_shapely_list_and_crs_mismatch(self):
        geoms = [box(0, 0, 3, 3), box(10, 10, 12, 12)]
        result = pairwise_clip(geoms, self.clip_geom)
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result[0].area, 6.25, places=6)

        wrong_crs = gpd.GeoDataFrame(geometry=[self.clip_geom], crs="EPSG:4326")
        with self.assertRaises(ValueError):
            pairwise_clip(self.gdf, wrong_crs)

    def test_clip_empty_and_custom_geom_col(self):
        custom = gpd.GeoDataFrame(
            {"id": [1], "shape": [box(0, 0, 3, 3)]}, geometry="shape", crs="EPSG:3857"
        )
        res = pairwise_clip(custom, box(0, 0, 1, 1))
        self.assertEqual(res.geometry.name, "shape")
        self.assertAlmostEqual(res.geometry.area.sum(), 1.0, places=6)

        empty_res = pairwise_clip(custom, box(50, 50, 60, 60))
        self.assertEqual(len(empty_res), 0)
        self.assertEqual(empty_res.geometry.name, "shape")
        self.assertEqual(empty_res.crs, custom.crs)


@unittest.skipIf(not GEOSPATIAL_AVAILABLE, "Geospatial libraries not available")
class TestPairwiseDissolve(unittest.TestCase):
    def setUp(self):
        self.gdf = gpd.GeoDataFrame(
            {
                "category": ["A", "A", "B", "B"],
                "value": [1, 2, 3, 4],
                "geometry": [
                    box(0, 0, 1, 1),
                    box(1, 0, 2, 1),
                    box(0, 1, 1, 2),
                    box(1, 1, 2, 2),
                ],
            },
            index=[10, 20, 30, 40],  # Non-default index to catch mask-alignment bugs
            crs="EPSG:3857",
        )

    def test_dissolve_by_attribute_all_backends(self):
        for cfg in _backends():
            with self.subTest(cfg=cfg):
                result = pairwise_dissolve(
                    self.gdf, by="category", aggfunc="sum", config=cfg
                )
                self.assertEqual(len(result), 2)
                self.assertEqual(result.crs, self.gdf.crs)
                values = dict(zip(result["category"], result["value"], strict=True))
                self.assertEqual(values, {"A": 3, "B": 7})
                self.assertAlmostEqual(result.geometry.area.sum(), 4.0, places=6)

    def test_dissolve_all_and_split_multipart(self):
        disjoint = gpd.GeoDataFrame(
            {"v": [1, 2]},
            geometry=[box(0, 0, 1, 1), box(5, 5, 6, 6)],
            crs="EPSG:3857",
        )
        for cfg in _backends():
            with self.subTest(cfg=cfg):
                single = pairwise_dissolve(disjoint, aggfunc="sum", config=cfg)
                self.assertEqual(len(single), 1)
                self.assertEqual(single["v"].iloc[0], 3)
                self.assertAlmostEqual(single.geometry.area.sum(), 2.0, places=6)

        exploded = pairwise_dissolve(disjoint, split_multipart=True)
        self.assertEqual(len(exploded), 2)

    def test_dissolve_geometries_and_empty(self):
        geoms = [box(0, 0, 1, 1), box(1, 0, 2, 1)]
        result = pairwise_dissolve(
            geoms, config=ParallelConfig(factor=2, backend="processes", min_features=1)
        )
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result[0].area, 2.0, places=6)

        empty_res = pairwise_dissolve(self.gdf.iloc[0:0], by="category")
        self.assertEqual(len(empty_res), 0)
        self.assertEqual(empty_res.crs, self.gdf.crs)


@unittest.skipIf(not GEOSPATIAL_AVAILABLE, "Geospatial libraries not available")
class TestPairwiseErase(unittest.TestCase):
    def setUp(self):
        self.gdf = gpd.GeoDataFrame(
            {"id": [1, 2]},
            geometry=[box(0, 0, 3, 3), box(10, 10, 12, 12)],
            crs="EPSG:3857",
        )
        self.erase_geom = box(1, 1, 2, 2)

    def test_erase_all_backends_and_exact_area(self):
        # 9 - 1 = 8 for first box, 4 untouched for second box -> total 12
        for cfg in _backends():
            with self.subTest(cfg=cfg):
                result = pairwise_erase(self.gdf, self.erase_geom, config=cfg)
                self.assertEqual(len(result), 2)
                self.assertEqual(result.crs, self.gdf.crs)
                self.assertAlmostEqual(result.geometry.area.sum(), 12.0, places=6)

    def test_erase_all_removed_and_empty_erase(self):
        completely_erased = pairwise_erase(self.gdf.iloc[:1], box(-1, -1, 5, 5))
        self.assertEqual(len(completely_erased), 0)
        self.assertEqual(completely_erased.crs, self.gdf.crs)

        unchanged = pairwise_erase(self.gdf, [])
        self.assertEqual(len(unchanged), 2)
        self.assertAlmostEqual(unchanged.geometry.area.sum(), 13.0, places=6)

    def test_erase_shapely_list_and_crs_mismatch(self):
        res = pairwise_erase([box(0, 0, 3, 3)], self.erase_geom)
        self.assertEqual(len(res), 1)
        self.assertAlmostEqual(res[0].area, 8.0, places=6)

        wrong_crs = gpd.GeoDataFrame(geometry=[self.erase_geom], crs="EPSG:4326")
        with self.assertRaises(ValueError):
            pairwise_erase(self.gdf, wrong_crs)


@unittest.skipIf(not GEOSPATIAL_AVAILABLE, "Geospatial libraries not available")
class TestPairwiseIntersect(unittest.TestCase):
    def setUp(self):
        self.gdf1 = gpd.GeoDataFrame(
            {"a": [1, 2]},
            geometry=[box(0, 0, 2, 2), box(1, 1, 3, 3)],
            crs="EPSG:3857",
        )
        self.gdf2 = gpd.GeoDataFrame(
            {"b": [10]},
            geometry=[box(0.5, 0.5, 1.5, 1.5)],
            crs="EPSG:3857",
        )

    def test_two_layer_intersect_all_backends(self):
        for cfg in _backends():
            with self.subTest(cfg=cfg):
                result = pairwise_intersect(self.gdf1, self.gdf2, config=cfg)
                self.assertEqual(len(result), 2)
                self.assertEqual(result.crs, self.gdf1.crs)
                self.assertIn("a_1", result.columns)
                self.assertIn("b_2", result.columns)
                # Area: 1.0 + 0.25 = 1.25
                self.assertAlmostEqual(result.geometry.area.sum(), 1.25, places=6)

    def test_two_distinct_gdfs_with_identical_geom_at_same_index(self):
        # Regression test: previously skipped when idx1 == idx2 and geom1.equals(geom2)
        g1 = gpd.GeoDataFrame({"a": [1]}, geometry=[box(0, 0, 2, 2)], crs="EPSG:3857")
        g2 = gpd.GeoDataFrame({"b": [2]}, geometry=[box(0, 0, 2, 2)], crs="EPSG:3857")
        res = pairwise_intersect(g1, g2)
        self.assertEqual(len(res), 1)
        self.assertAlmostEqual(res.geometry.iloc[0].area, 4.0, places=6)

    def test_self_intersect_no_duplicates_gdf_and_list(self):
        # Two overlapping boxes -> exactly 1 unordered pair of area 1.0
        for cfg in _backends():
            with self.subTest(cfg=cfg):
                res_gdf = pairwise_intersect(self.gdf1, config=cfg)
                self.assertEqual(len(res_gdf), 1)
                self.assertAlmostEqual(res_gdf.geometry.iloc[0].area, 1.0, places=6)

                res_list = pairwise_intersect([box(0, 0, 2, 2), box(1, 1, 3, 3)], config=cfg)
                self.assertEqual(len(res_list), 1)
                self.assertAlmostEqual(res_list[0].area, 1.0, places=6)

    def test_intersect_keep_geom_type_drops_boundary_touches(self):
        adjacent = gpd.GeoDataFrame(
            geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)], crs="EPSG:3857"
        )
        raw = pairwise_intersect(adjacent)
        self.assertEqual(len(raw), 1)  # Shared LineString edge
        filtered = pairwise_intersect(adjacent, keep_geom_type=True)
        self.assertEqual(len(filtered), 0)

    def test_intersect_crs_mismatch(self):
        wrong = self.gdf2.to_crs("EPSG:4326")
        with self.assertRaises(ValueError):
            pairwise_intersect(self.gdf1, wrong)


@unittest.skipIf(not GEOSPATIAL_AVAILABLE, "Geospatial libraries not available")
class TestPairwiseIntegrate(unittest.TestCase):
    def test_integrate_snaps_vertices_symmetrically(self):
        gdf = gpd.GeoDataFrame(
            geometry=[
                LineString([(0, 0), (1, 0)]),
                LineString([(1.002, 0), (2, 0)]),
                LineString([(5, 5), (6, 5)]),  # Far away -> untouched
            ],
            crs="EPSG:3857",
        )
        for cfg in _backends():
            with self.subTest(cfg=cfg):
                result = pairwise_integrate(gdf, tolerance=0.01, config=cfg)
                self.assertEqual(len(result), 3)
                self.assertEqual(result.crs, gdf.crs)
                # Endpoints of line 0 and line 1 should now meet at (1.001, 0)
                self.assertEqual(
                    result.geometry.iloc[0].distance(result.geometry.iloc[1]), 0.0
                )
                self.assertEqual(result.geometry.iloc[0].coords[-1], (1.001, 0.0))
                self.assertEqual(result.geometry.iloc[1].coords[0], (1.001, 0.0))
                # Untouched far line stays at exact coordinates
                self.assertEqual(
                    list(result.geometry.iloc[2].coords), [(5.0, 5.0), (6.0, 5.0)]
                )

    def test_integrate_shapely_list_and_validation(self):
        lines = [LineString([(0, 0), (1, 0)]), LineString([(1.004, 0), (2, 0)])]
        res = pairwise_integrate(lines, tolerance=0.01)
        self.assertEqual(res[0].distance(res[1]), 0.0)

        with self.assertRaises(ValueError):
            pairwise_integrate(lines, tolerance=-0.1)

        geo_gdf = gpd.GeoDataFrame(geometry=[Point(0, 0), Point(0.001, 0)], crs="EPSG:4326")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pairwise_integrate(geo_gdf, tolerance=0.01)
        self.assertTrue(any("geographic CRS" in str(w.message) for w in caught))


@unittest.skipIf(not GEOSPATIAL_AVAILABLE, "Geospatial libraries not available")
class TestNewOperations(unittest.TestCase):
    def setUp(self):
        self.g1 = gpd.GeoDataFrame(
            {"a": [1]}, geometry=[box(0, 0, 2, 2)], crs="EPSG:3857"
        )
        self.g2 = gpd.GeoDataFrame(
            {"b": [2]}, geometry=[box(1, 1, 3, 3)], crs="EPSG:3857"
        )

    def test_pairwise_union(self):
        # Union of two 2x2 boxes overlapping by 1x1 -> total area = 7.0 in 3 parts
        for cfg in _backends():
            with self.subTest(cfg=cfg):
                res = pairwise_union(self.g1, self.g2, config=cfg, keep_geom_type=True)
                self.assertEqual(len(res), 3)
                self.assertEqual(res.crs, self.g1.crs)
                self.assertAlmostEqual(res.geometry.area.sum(), 7.0, places=6)

        res_list = pairwise_union([box(0, 0, 2, 2)], [box(1, 1, 3, 3)])
        self.assertEqual(len(res_list), 3)
        self.assertAlmostEqual(sum(g.area for g in res_list), 7.0, places=6)

    def test_pairwise_symmetric_difference(self):
        # XOR of two 2x2 boxes overlapping by 1x1 -> total area = 6.0 in 2 parts
        for cfg in _backends():
            with self.subTest(cfg=cfg):
                res = pairwise_symmetric_difference(
                    self.g1, self.g2, config=cfg, keep_geom_type=True
                )
                self.assertEqual(len(res), 2)
                self.assertEqual(res.crs, self.g1.crs)
                self.assertAlmostEqual(res.geometry.area.sum(), 6.0, places=6)

        res_list = pairwise_symmetric_difference([box(0, 0, 2, 2)], [box(1, 1, 3, 3)])
        self.assertEqual(len(res_list), 2)
        self.assertAlmostEqual(sum(g.area for g in res_list), 6.0, places=6)

    def test_pairwise_spatial_join(self):
        pts = gpd.GeoDataFrame(
            {"name": ["inside", "outside"], "id": [1, 2]},
            geometry=[Point(0.5, 0.5), Point(10, 10)],
            crs="EPSG:3857",
        )
        zones = gpd.GeoDataFrame(
            {"zone": ["Z1"], "id": [99]},
            geometry=[box(0, 0, 2, 2)],
            crs="EPSG:3857",
        )

        for cfg in _backends():
            with self.subTest(cfg=cfg):
                inner = pairwise_spatial_join(pts, zones, how="inner", predicate="within", config=cfg)
                self.assertEqual(len(inner), 1)
                self.assertEqual(inner["name"].iloc[0], "inside")
                self.assertEqual(inner["zone"].iloc[0], "Z1")
                self.assertIn("id_left", inner.columns)
                self.assertIn("id_right", inner.columns)

                left = pairwise_spatial_join(pts, zones, how="left", predicate="within", config=cfg)
                self.assertEqual(len(left), 2)

        # dwithin predicate
        near = pairwise_spatial_join(
            pts, zones, how="inner", predicate="dwithin", distance=12.0
        )
        self.assertEqual(len(near), 2)

        with self.assertRaises(ValueError):
            pairwise_spatial_join(pts, zones, predicate="dwithin")

    def test_pairwise_simplify(self):
        # Circle polygon has many vertices; simplifying reduces vertex count
        circle = Point(0, 0).buffer(10.0, quad_segs=32)
        gdf = gpd.GeoDataFrame(
            {"id": [1, 2]}, geometry=[circle, Point(5, 5).buffer(10.0, quad_segs=32)], crs="EPSG:3857"
        )
        orig_vertices = len(circle.exterior.coords)

        for cfg in _backends():
            with self.subTest(cfg=cfg):
                simplified = pairwise_simplify(gdf, tolerance=1.0, config=cfg)
                self.assertEqual(len(simplified), 2)
                self.assertEqual(simplified.crs, gdf.crs)
                for geom in simplified.geometry:
                    self.assertTrue(geom.is_valid)
                    self.assertLess(len(geom.exterior.coords), orig_vertices)

        # Shapely list
        simp_list = pairwise_simplify([circle], tolerance=1.0)
        self.assertLess(len(simp_list[0].exterior.coords), orig_vertices)

        with self.assertRaises(ValueError):
            pairwise_simplify(gdf, tolerance=-1.0)


if __name__ == "__main__":
    unittest.main()
