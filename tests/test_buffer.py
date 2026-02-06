"""
Unit tests for the pairwise_buffer function.

Note: These tests require geopandas and shapely to be installed.
"""

import unittest
try:
    import geopandas as gpd
    from shapely.geometry import Point, Polygon
    GEOSPATIAL_AVAILABLE = True
except ImportError:
    GEOSPATIAL_AVAILABLE = False

from pairwise.buffer import pairwise_buffer
from pairwise.utils import detect_input_type
from pairwise.config import ParallelConfig


@unittest.skipIf(not GEOSPATIAL_AVAILABLE, "Geospatial libraries not available")
class TestPairwiseBuffer(unittest.TestCase):
    """Test cases for pairwise_buffer function."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create simple test data
        self.points = [Point(0, 0), Point(1, 1), Point(2, 2)]
        self.gdf = gpd.GeoDataFrame(geometry=self.points)
    
    def test_basic_buffer(self):
        """Test basic buffer operation."""
        result = pairwise_buffer(self.gdf, distance=1.0)
        
        self.assertIsInstance(result, gpd.GeoDataFrame)
        self.assertEqual(len(result), len(self.gdf))
        
        # Check that geometries are buffered
        for geom in result.geometry:
            self.assertTrue(geom.is_valid)
            self.assertGreater(geom.area, 0)
    
    def test_buffer_with_config(self):
        """Test buffer with custom configuration."""
        config = ParallelConfig(factor=2)
        result = pairwise_buffer(self.gdf, distance=1.0, config=config)
        
        self.assertEqual(len(result), len(self.gdf))
    
    def test_buffer_shapely_list(self):
        """Test buffer with list of shapely geometries."""
        result = pairwise_buffer(self.points, distance=1.0)
        
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), len(self.points))
        
        for geom in result:
            self.assertTrue(geom.is_valid)
            self.assertGreater(geom.area, 0)
    
    def test_buffer_with_dissolve(self):
        """Test buffer with dissolve option."""
        # Create overlapping points
        close_points = [Point(0, 0), Point(0.5, 0), Point(1, 0)]
        gdf = gpd.GeoDataFrame(geometry=close_points)
        
        result = pairwise_buffer(gdf, distance=1.0, dissolve=True)
        
        # After dissolve, overlapping buffers should merge
        # Result may have fewer features
        self.assertLessEqual(len(result), len(gdf))
    
    def test_buffer_distance_variations(self):
        """Test buffer with different distances."""
        # Small distance
        result_small = pairwise_buffer(self.gdf, distance=0.5)
        
        # Large distance
        result_large = pairwise_buffer(self.gdf, distance=2.0)
        
        # Larger distance should create larger areas
        self.assertGreater(
            result_large.geometry.iloc[0].area,
            result_small.geometry.iloc[0].area
        )
    
    def test_single_process(self):
        """Test buffer in single process mode."""
        config = ParallelConfig(factor=1)
        result = pairwise_buffer(self.gdf, distance=1.0, config=config)
        
        self.assertEqual(len(result), len(self.gdf))


class TestDetectInputType(unittest.TestCase):
    """Test cases for input type detection."""
    
    @unittest.skipIf(not GEOSPATIAL_AVAILABLE, "Geospatial libraries not available")
    def test_detect_geodataframe(self):
        """Test detection of GeoDataFrame."""
        gdf = gpd.GeoDataFrame(geometry=[Point(0, 0)])
        result = detect_input_type(gdf)
        self.assertEqual(result, "geopandas")
    
    @unittest.skipIf(not GEOSPATIAL_AVAILABLE, "Geospatial libraries not available")
    def test_detect_shapely_list(self):
        """Test detection of shapely geometry list."""
        geoms = [Point(0, 0), Point(1, 1)]
        result = detect_input_type(geoms)
        self.assertEqual(result, "shapely_list")
    
    def test_detect_generic(self):
        """Test detection of generic input."""
        generic = [1, 2, 3]
        result = detect_input_type(generic)
        self.assertEqual(result, "generic")


if __name__ == "__main__":
    unittest.main()
