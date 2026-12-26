"""
Unit tests for pairwise_buffer and input type detection.
"""

import unittest
import warnings

try:
    import geopandas as gpd
    from shapely.geometry import LineString, Point

    GEOSPATIAL_AVAILABLE = True
except ImportError:
    GEOSPATIAL_AVAILABLE = False

from pairwise.buffer import pairwise_buffer
from pairwise.config import ParallelConfig
from pairwise.utils import detect_input_type


@unittest.skipIf(not GEOSPATIAL_AVAILABLE, "Geospatial libraries not available")
class TestPairwiseBuffer(unittest.TestCase):
    """Test cases for pairwise_buffer function."""

    def setUp(self):
        self.points = [Point(0, 0), Point(1, 1), Point(2, 2), Point(3, 3)]
        self.gdf = gpd.GeoDataFrame(
            {"id": [1, 2, 3, 4], "dist": [0.5, 1.0, 1.5, 2.0]},
            geometry=self.points,
            crs="EPSG:3857",
        )

    def test_basic_buffer_and_crs_preservation(self):
        result = pairwise_buffer(self.gdf, distance=1.0)
        self.assertIsInstance(result, gpd.GeoDataFrame)
        self.assertEqual(len(result), len(self.gdf))
        self.assertEqual(result.crs, self.gdf.crs)
        for geom in result.geometry:
            self.assertTrue(geom.is_valid)
            self.assertAlmostEqual(geom.area, 3.14159, places=1)

    def test_threads_and_processes_equivalence(self):
        single = pairwise_buffer(self.gdf, distance=1.0, config=ParallelConfig(factor=1))
        threaded = pairwise_buffer(
            self.gdf,
            distance=1.0,
            config=ParallelConfig(factor=2, backend="threads", min_features=1),
        )
        multiproc = pairwise_buffer(
            self.gdf,
            distance=1.0,
            config=ParallelConfig(factor=2, backend="processes", min_features=1),
        )
        for other in (threaded, multiproc):
            self.assertEqual(len(other), len(single))
            for g1, g2 in zip(single.geometry, other.geometry, strict=True):
                self.assertTrue(g1.equals_exact(g2, tolerance=1e-9))

    def test_per_feature_distance_column_and_sequence(self):
        cfg = ParallelConfig(factor=2, backend="processes", min_features=1)

        by_col = pairwise_buffer(self.gdf, distance="dist", config=cfg)
        by_seq = pairwise_buffer(self.gdf, distance=[0.5, 1.0, 1.5, 2.0], config=cfg)
        list_seq = pairwise_buffer(self.points, distance=[0.5, 1.0, 1.5, 2.0], config=cfg)

        areas = [g.area for g in by_col.geometry]
        self.assertTrue(all(a < b for a, b in zip(areas, areas[1:], strict=False)))
        for g1, g2, g3 in zip(by_col.geometry, by_seq.geometry, list_seq, strict=True):
            self.assertAlmostEqual(g1.area, g2.area, places=6)
            self.assertAlmostEqual(g1.area, g3.area, places=6)

        with self.assertRaises(KeyError):
            pairwise_buffer(self.gdf, distance="missing_col")
        with self.assertRaises(ValueError):
            pairwise_buffer(self.gdf, distance=[1.0, 2.0])

    def test_buffer_with_dissolve_gdf_and_list(self):
        close_points = [Point(0, 0), Point(0.5, 0), Point(1, 0)]
        gdf = gpd.GeoDataFrame(
            {"grp": ["A", "A", "B"], "val": [1, 2, 3]},
            geometry=close_points,
            crs="EPSG:3857",
        )

        dissolved_all = pairwise_buffer(gdf, distance=1.0, dissolve=True)
        self.assertEqual(len(dissolved_all), 1)

        dissolved_by = pairwise_buffer(
            gdf, distance=1.0, dissolve_by="grp", aggfunc="sum"
        )
        self.assertEqual(len(dissolved_by), 2)
        self.assertEqual(dissolved_by.loc["A", "val"], 3)

        # Shapely list with dissolve=True now actually dissolves
        dissolved_list = pairwise_buffer(close_points, distance=1.0, dissolve=True)
        self.assertIsInstance(dissolved_list, list)
        self.assertEqual(len(dissolved_list), 1)
        self.assertGreater(dissolved_list[0].area, 3.5)

    def test_single_sided_buffer(self):
        line_gdf = gpd.GeoDataFrame(
            geometry=[LineString([(0, 0), (10, 0)])], crs="EPSG:3857"
        )
        both = pairwise_buffer(line_gdf, distance=1.0)
        one_side = pairwise_buffer(line_gdf, distance=1.0, single_sided=True)
        self.assertLess(one_side.geometry.iloc[0].area, both.geometry.iloc[0].area * 0.6)

    def test_custom_geometry_column_and_empty_input(self):
        gdf_custom = gpd.GeoDataFrame(
            {"id": [1, 2], "geom": [Point(0, 0), Point(2, 2)]},
            geometry="geom",
            crs="EPSG:3857",
        )
        res = pairwise_buffer(gdf_custom, distance=0.5)
        self.assertEqual(res.geometry.name, "geom")
        self.assertEqual(res.crs, gdf_custom.crs)

        empty = gdf_custom.iloc[0:0]
        empty_res = pairwise_buffer(empty, distance=0.5)
        self.assertEqual(len(empty_res), 0)
        self.assertEqual(empty_res.geometry.name, "geom")
        self.assertEqual(empty_res.crs, empty.crs)

        self.assertEqual(pairwise_buffer([], distance=1.0), [])

    def test_geographic_crs_warning(self):
        geo_gdf = gpd.GeoDataFrame(geometry=[Point(0, 0)], crs="EPSG:4326")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pairwise_buffer(geo_gdf, distance=0.01)
        self.assertTrue(any("geographic CRS" in str(w.message) for w in caught))


class TestDetectInputType(unittest.TestCase):
    """Test cases for input type detection."""

    @unittest.skipIf(not GEOSPATIAL_AVAILABLE, "Geospatial libraries not available")
    def test_detect_geodataframe(self):
        gdf = gpd.GeoDataFrame(geometry=[Point(0, 0)])
        self.assertEqual(detect_input_type(gdf), "geopandas")
        self.assertEqual(detect_input_type(gdf.iloc[0:0]), "geopandas")

    @unittest.skipIf(not GEOSPATIAL_AVAILABLE, "Geospatial libraries not available")
    def test_detect_shapely_list(self):
        self.assertEqual(detect_input_type([Point(0, 0), Point(1, 1)]), "shapely_list")

    def test_detect_generic(self):
        self.assertEqual(detect_input_type([1, 2, 3]), "generic")
        self.assertEqual(detect_input_type([]), "generic")


if __name__ == "__main__":
    unittest.main()
