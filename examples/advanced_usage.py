"""
Advanced example showing custom operations with PairwiseProcessor.

This demonstrates how to use the core PairwiseProcessor for custom
geospatial operations beyond the built-in buffer function.
"""

from pairwise import PairwiseProcessor, ParallelConfig
import geopandas as gpd
from shapely.geometry import Point, LineString, Polygon
import pandas as pd


def main():
    print("Advanced Pairwise Processing Example")
    print("=" * 50)
    
    # Create sample data
    print("\n1. Creating sample geometric data...")
    polygons = []
    for i in range(50):
        for j in range(50):
            # Create small squares
            x, y = i * 2, j * 2
            poly = Polygon([
                (x, y), (x+1, y), (x+1, y+1), (x, y+1), (x, y)
            ])
            polygons.append(poly)
    
    gdf = gpd.GeoDataFrame(geometry=polygons)
    print(f"   Created {len(gdf)} polygons")
    
    # Example 1: Custom area calculation
    print("\n2. Parallel area calculation...")
    
    def calculate_areas(batch):
        """Calculate areas for a batch of polygons."""
        batch_copy = batch.copy()
        batch_copy['area'] = batch_copy.geometry.area
        return batch_copy
    
    config = ParallelConfig(factor=4)
    processor = PairwiseProcessor(config)
    
    result = processor.process_features(
        features=gdf,
        operation=calculate_areas,
        merge_function=lambda results: pd.concat(results, ignore_index=True)
    )
    
    print(f"   Calculated areas for {len(result)} polygons")
    print(f"   Total area: {result['area'].sum():.2f}")
    print(f"   Mean area: {result['area'].mean():.2f}")
    
    # Example 2: Custom centroid calculation
    print("\n3. Parallel centroid calculation...")
    
    def calculate_centroids(batch):
        """Calculate centroids for a batch of polygons."""
        batch_copy = batch.copy()
        batch_copy['geometry'] = batch_copy.geometry.centroid
        return batch_copy
    
    centroids = processor.process_features(
        features=gdf,
        operation=calculate_centroids,
        merge_function=lambda results: pd.concat(results, ignore_index=True)
    )
    
    print(f"   Calculated centroids for {len(centroids)} polygons")
    print(f"   First centroid: {centroids.geometry.iloc[0]}")
    
    # Example 3: Pairwise intersection
    print("\n4. Pairwise spatial operations...")
    
    # Create a smaller test dataset
    small_gdf = gdf.head(100)
    
    def find_intersections(batch, all_features):
        """Find intersections between batch and all features."""
        results = []
        for idx1, row1 in batch.iterrows():
            for idx2, row2 in all_features.iterrows():
                if idx1 < idx2:  # Avoid duplicates
                    if row1.geometry.intersects(row2.geometry):
                        intersection = row1.geometry.intersection(row2.geometry)
                        if not intersection.is_empty:
                            results.append({
                                'id1': idx1,
                                'id2': idx2,
                                'geometry': intersection
                            })
        return results
    
    intersections = processor.process_pairwise(
        features1=small_gdf,
        features2=small_gdf,
        operation=find_intersections,
        merge_function=lambda results: [item for sublist in results for item in sublist]
    )
    
    print(f"   Found {len(intersections)} intersections")
    
    # Example 4: Complex multi-step operation
    print("\n5. Complex multi-step operation...")
    
    def complex_operation(batch):
        """Perform multiple operations on a batch."""
        batch_copy = batch.copy()
        # Buffer
        batch_copy['geometry'] = batch_copy.geometry.buffer(0.5)
        # Calculate area
        batch_copy['buffered_area'] = batch_copy.geometry.area
        # Calculate perimeter
        batch_copy['perimeter'] = batch_copy.geometry.length
        # Calculate compactness (area/perimeter ratio)
        batch_copy['compactness'] = batch_copy['buffered_area'] / batch_copy['perimeter']
        return batch_copy
    
    complex_result = processor.process_features(
        features=gdf.head(500),  # Use subset for speed
        operation=complex_operation,
        merge_function=lambda results: pd.concat(results, ignore_index=True)
    )
    
    print(f"   Processed {len(complex_result)} polygons")
    print(f"   Mean compactness: {complex_result['compactness'].mean():.4f}")
    print(f"   Mean buffered area: {complex_result['buffered_area'].mean():.2f}")
    
    # Example 5: Using different batch sizes
    print("\n6. Testing different batch sizes...")
    
    def simple_buffer(batch):
        batch_copy = batch.copy()
        batch_copy['geometry'] = batch_copy.geometry.buffer(0.3)
        return batch_copy
    
    test_gdf = gdf.head(200)
    
    # Automatic batch size
    result_auto = processor.process_features(
        features=test_gdf,
        operation=simple_buffer,
        merge_function=lambda results: pd.concat(results, ignore_index=True)
    )
    print(f"   Auto batch size: {len(result_auto)} features processed")
    
    # Custom batch size
    result_custom = processor.process_features(
        features=test_gdf,
        operation=simple_buffer,
        batch_size=25,
        merge_function=lambda results: pd.concat(results, ignore_index=True)
    )
    print(f"   Custom batch size (25): {len(result_custom)} features processed")
    
    print("\n✓ All advanced examples completed successfully!")


if __name__ == "__main__":
    main()
