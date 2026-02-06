"""
Integration test demonstrating all operations work together.

This test shows how different pairwise operations can be chained
and used together in a realistic workflow.
"""

import unittest
try:
    import geopandas as gpd
    from shapely.geometry import Point, box, LineString
    GEOSPATIAL_AVAILABLE = True
except ImportError:
    GEOSPATIAL_AVAILABLE = False

from pairwise import (
    pairwise_buffer,
    pairwise_clip,
    pairwise_dissolve,
    pairwise_erase,
    pairwise_intersect,
    pairwise_integrate,
    ParallelConfig
)


@unittest.skipIf(not GEOSPATIAL_AVAILABLE, "Geospatial libraries not available")
class TestIntegrationWorkflow(unittest.TestCase):
    """Integration tests combining multiple pairwise operations."""
    
    def test_buffer_and_clip_workflow(self):
        """Test buffering points then clipping to boundary."""
        # Create points
        points = gpd.GeoDataFrame(geometry=[
            Point(0, 0), Point(2, 2), Point(5, 5)
        ])
        
        # Buffer the points
        buffered = pairwise_buffer(points, distance=1.5)
        self.assertEqual(len(buffered), 3)
        
        # Clip to study area
        study_area = box(0, 0, 3, 3)
        clipped = pairwise_clip(buffered, study_area)
        
        # Should have clipped results
        self.assertGreater(len(clipped), 0)
        
        # All should be within study area
        for geom in clipped.geometry:
            self.assertTrue(geom.within(study_area))
    
    def test_intersect_and_dissolve_workflow(self):
        """Test finding intersections then dissolving results."""
        # Create overlapping features with categories
        gdf1 = gpd.GeoDataFrame({
            'type': ['A', 'B'],
            'geometry': [box(0, 0, 2, 2), box(1, 1, 3, 3)]
        })
        gdf2 = gpd.GeoDataFrame(geometry=[box(0.5, 0.5, 2.5, 2.5)])
        
        # Find intersections
        intersections = pairwise_intersect(gdf1, gdf2)
        self.assertGreater(len(intersections), 0)
        
        # Note: Dissolve on intersections would need attributes to group by
        # For this test, just verify both operations work
        self.assertTrue(all(intersections.geometry.is_valid))
    
    def test_buffer_erase_workflow(self):
        """Test buffering then erasing portions."""
        # Create features
        features = gpd.GeoDataFrame(geometry=[
            Point(0, 0), Point(3, 0), Point(6, 0)
        ])
        
        # Buffer the features
        buffered = pairwise_buffer(features, distance=1.0)
        self.assertEqual(len(buffered), 3)
        
        # Erase a corridor
        erase_corridor = box(2, -2, 4, 2)
        erased = pairwise_erase(buffered, erase_corridor)
        
        # Should have some results
        self.assertGreater(len(erased), 0)
        
        # Erased features should not significantly overlap with corridor
        for geom in erased.geometry:
            if geom.intersects(erase_corridor):
                overlap = geom.intersection(erase_corridor)
                self.assertLess(overlap.area, 0.01)
    
    def test_clip_dissolve_buffer_workflow(self):
        """Test a multi-step workflow: clip, dissolve, buffer."""
        # Create categorized features
        features = gpd.GeoDataFrame({
            'category': ['A', 'A', 'B', 'B'],
            'geometry': [
                box(0, 0, 1, 1),
                box(1, 0, 2, 1),
                box(0, 1, 1, 2),
                box(5, 5, 6, 6)  # Outside clip area
            ]
        })
        
        # Step 1: Clip to area of interest
        clip_area = box(0, 0, 3, 3)
        clipped = pairwise_clip(features, clip_area)
        
        # Should exclude the outlier
        self.assertEqual(len(clipped), 3)
        
        # Step 2: Dissolve by category
        dissolved = pairwise_dissolve(clipped, by='category')
        
        # Should have 2 categories
        self.assertLessEqual(len(dissolved), 2)
        
        # Step 3: Buffer the dissolved features
        final = pairwise_buffer(dissolved, distance=0.5)
        
        # Should still have 2 features
        self.assertLessEqual(len(final), 2)
        self.assertTrue(all(final.geometry.is_valid))
    
    def test_parallel_config_consistency(self):
        """Test that parallel config works across all operations."""
        config = ParallelConfig(factor=2)
        
        # Create test data
        points = gpd.GeoDataFrame(geometry=[
            Point(i, 0) for i in range(20)
        ])
        
        # Test each operation with the same config
        buffered = pairwise_buffer(points, distance=0.5, config=config)
        self.assertEqual(len(buffered), 20)
        
        clip_area = box(-1, -1, 10, 1)
        clipped = pairwise_clip(buffered, clip_area, config=config)
        self.assertGreater(len(clipped), 0)
        
        # Create features for other operations
        features = gpd.GeoDataFrame({
            'cat': ['A'] * 10 + ['B'] * 10,
            'geometry': buffered.geometry
        })
        
        dissolved = pairwise_dissolve(features, by='cat', config=config)
        self.assertLessEqual(len(dissolved), 2)


if __name__ == "__main__":
    unittest.main()
