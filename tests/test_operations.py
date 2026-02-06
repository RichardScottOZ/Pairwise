"""
Unit tests for the new pairwise operations (clip, dissolve, erase, intersect, integrate).

Note: These tests require geopandas and shapely to be installed.
"""

import unittest
try:
    import geopandas as gpd
    from shapely.geometry import Point, Polygon, box, LineString
    GEOSPATIAL_AVAILABLE = True
except ImportError:
    GEOSPATIAL_AVAILABLE = False

from pairwise.clip import pairwise_clip
from pairwise.dissolve import pairwise_dissolve
from pairwise.erase import pairwise_erase
from pairwise.intersect import pairwise_intersect
from pairwise.integrate import pairwise_integrate
from pairwise.config import ParallelConfig


@unittest.skipIf(not GEOSPATIAL_AVAILABLE, "Geospatial libraries not available")
class TestPairwiseClip(unittest.TestCase):
    """Test cases for pairwise_clip function."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.gdf = gpd.GeoDataFrame(geometry=[
            box(0, 0, 3, 3),
            box(2, 2, 5, 5)
        ])
        self.clip_geom = box(0, 0, 2.5, 2.5)
    
    def test_basic_clip(self):
        """Test basic clip operation."""
        result = pairwise_clip(self.gdf, self.clip_geom)
        
        self.assertIsInstance(result, gpd.GeoDataFrame)
        self.assertGreater(len(result), 0)
        
        # Check that all geometries are within clip bounds
        for geom in result.geometry:
            self.assertTrue(geom.is_valid)
            self.assertTrue(geom.within(self.clip_geom))
    
    def test_clip_with_config(self):
        """Test clip with custom configuration."""
        config = ParallelConfig(factor=2)
        result = pairwise_clip(self.gdf, self.clip_geom, config=config)
        
        self.assertIsInstance(result, gpd.GeoDataFrame)
    
    def test_clip_shapely_list(self):
        """Test clip with list of shapely geometries."""
        geoms = [box(0, 0, 3, 3), box(2, 2, 5, 5)]
        result = pairwise_clip(geoms, self.clip_geom)
        
        self.assertIsInstance(result, list)
        self.assertGreater(len(result), 0)


@unittest.skipIf(not GEOSPATIAL_AVAILABLE, "Geospatial libraries not available")
class TestPairwiseDissolve(unittest.TestCase):
    """Test cases for pairwise_dissolve function."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.gdf = gpd.GeoDataFrame({
            'category': ['A', 'A', 'B', 'B'],
            'value': [1, 2, 3, 4],
            'geometry': [
                box(0, 0, 1, 1),
                box(1, 0, 2, 1),
                box(0, 1, 1, 2),
                box(1, 1, 2, 2)
            ]
        })
    
    def test_dissolve_by_attribute(self):
        """Test dissolve by attribute."""
        result = pairwise_dissolve(self.gdf, by='category')
        
        self.assertIsInstance(result, gpd.GeoDataFrame)
        # Should have one feature per category
        self.assertLessEqual(len(result), 2)
    
    def test_dissolve_all(self):
        """Test dissolve all features."""
        result = pairwise_dissolve(self.gdf)
        
        self.assertIsInstance(result, gpd.GeoDataFrame)
        # Should have one feature
        self.assertEqual(len(result), 1)
    
    def test_dissolve_geometries(self):
        """Test dissolve with geometry list."""
        geoms = [box(0, 0, 1, 1), box(1, 0, 2, 1)]
        result = pairwise_dissolve(geoms)
        
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 1)


@unittest.skipIf(not GEOSPATIAL_AVAILABLE, "Geospatial libraries not available")
class TestPairwiseErase(unittest.TestCase):
    """Test cases for pairwise_erase function."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.gdf = gpd.GeoDataFrame(geometry=[
            box(0, 0, 3, 3)
        ])
        self.erase_geom = box(1, 1, 2, 2)
    
    def test_basic_erase(self):
        """Test basic erase operation."""
        result = pairwise_erase(self.gdf, self.erase_geom)
        
        self.assertIsInstance(result, gpd.GeoDataFrame)
        self.assertGreater(len(result), 0)
        
        # Check that erased area does not intersect erase geometry
        for geom in result.geometry:
            self.assertTrue(geom.is_valid)
            # Allow slight boundary touching due to floating point precision
            if geom.intersects(self.erase_geom):
                # If there's an intersection, it should be minimal (boundary only)
                intersection = geom.intersection(self.erase_geom)
                self.assertLess(intersection.area, 0.001, "Erase did not properly remove area")
    
    def test_erase_with_config(self):
        """Test erase with custom configuration."""
        config = ParallelConfig(factor=2)
        result = pairwise_erase(self.gdf, self.erase_geom, config=config)
        
        self.assertIsInstance(result, gpd.GeoDataFrame)
    
    def test_erase_shapely_list(self):
        """Test erase with list of shapely geometries."""
        geoms = [box(0, 0, 3, 3)]
        result = pairwise_erase(geoms, self.erase_geom)
        
        self.assertIsInstance(result, list)


@unittest.skipIf(not GEOSPATIAL_AVAILABLE, "Geospatial libraries not available")
class TestPairwiseIntersect(unittest.TestCase):
    """Test cases for pairwise_intersect function."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.gdf1 = gpd.GeoDataFrame(geometry=[
            box(0, 0, 2, 2),
            box(1, 1, 3, 3)
        ])
        self.gdf2 = gpd.GeoDataFrame(geometry=[
            box(0.5, 0.5, 1.5, 1.5)
        ])
    
    def test_basic_intersect(self):
        """Test basic intersect operation."""
        result = pairwise_intersect(self.gdf1, self.gdf2)
        
        self.assertIsInstance(result, gpd.GeoDataFrame)
        # Should have intersections
        self.assertGreater(len(result), 0)
    
    def test_self_intersect(self):
        """Test self-intersection."""
        result = pairwise_intersect(self.gdf1)
        
        self.assertIsInstance(result, gpd.GeoDataFrame)
    
    def test_intersect_with_config(self):
        """Test intersect with custom configuration."""
        config = ParallelConfig(factor=2)
        result = pairwise_intersect(self.gdf1, self.gdf2, config=config)
        
        self.assertIsInstance(result, gpd.GeoDataFrame)
    
    def test_intersect_shapely_list(self):
        """Test intersect with list of shapely geometries."""
        geoms1 = [box(0, 0, 2, 2)]
        geoms2 = [box(1, 1, 3, 3)]
        result = pairwise_intersect(geoms1, geoms2)
        
        self.assertIsInstance(result, list)


@unittest.skipIf(not GEOSPATIAL_AVAILABLE, "Geospatial libraries not available")
class TestPairwiseIntegrate(unittest.TestCase):
    """Test cases for pairwise_integrate function."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.gdf = gpd.GeoDataFrame(geometry=[
            LineString([(0, 0), (1, 0)]),
            LineString([(1.001, 0), (2, 0)])
        ])
    
    def test_basic_integrate(self):
        """Test basic integrate operation."""
        result = pairwise_integrate(self.gdf, tolerance=0.01)
        
        self.assertIsInstance(result, gpd.GeoDataFrame)
        self.assertEqual(len(result), len(self.gdf))
    
    def test_integrate_with_config(self):
        """Test integrate with custom configuration."""
        config = ParallelConfig(factor=2)
        result = pairwise_integrate(self.gdf, tolerance=0.01, config=config)
        
        self.assertIsInstance(result, gpd.GeoDataFrame)
    
    def test_integrate_shapely_list(self):
        """Test integrate with list of shapely geometries."""
        geoms = [
            LineString([(0, 0), (1, 0)]),
            LineString([(1.001, 0), (2, 0)])
        ]
        result = pairwise_integrate(geoms, tolerance=0.01)
        
        self.assertIsInstance(result, list)


if __name__ == "__main__":
    unittest.main()
