"""
Pairwise intersect implementation.

This module provides the pairwise_intersect function, similar to ESRI's
Pairwise Intersect tool, which computes geometric intersections between
features using parallel processing.
"""

from typing import Any, Optional, List

from .config import ParallelConfig
from .core import PairwiseProcessor
from .utils import detect_input_type, merge_geodataframe_results, merge_list_results


def pairwise_intersect(
    input_features: Any,
    intersect_features: Optional[Any] = None,
    config: Optional[ParallelConfig] = None
) -> Any:
    """
    Compute geometric intersection between features using parallel processing.
    
    This function mimics ESRI's Pairwise Intersect tool, dividing the input
    features into batches and computing intersections in parallel across
    multiple CPU cores for improved performance on large datasets.
    
    Unlike classic intersect which uses topology engine, pairwise intersect
    processes feature pairs directly for better performance.
    
    Parameters
    ----------
    input_features : Any
        Input features to intersect. Can be:
        - GeoDataFrame (geopandas)
        - List of geometries (shapely)
    intersect_features : Any, optional
        Features to intersect with. If None, intersects input_features with itself.
        Can be:
        - GeoDataFrame (geopandas)
        - List of geometries (shapely)
    config : ParallelConfig, optional
        Configuration for parallel processing. If None, uses all available cores.
    
    Returns
    -------
    Any
        Intersection results. Type matches input type when possible.
        - GeoDataFrame input returns GeoDataFrame
        - List input returns list
    
    Examples
    --------
    >>> import geopandas as gpd
    >>> from shapely.geometry import box
    >>> gdf1 = gpd.GeoDataFrame(geometry=[box(0,0,2,2), box(1,1,3,3)])
    >>> gdf2 = gpd.GeoDataFrame(geometry=[box(0.5,0.5,1.5,1.5)])
    >>> intersected = pairwise_intersect(gdf1, gdf2)
    
    >>> # Self-intersection
    >>> intersected = pairwise_intersect(gdf1)
    """
    # Initialize processor
    processor = PairwiseProcessor(config)
    
    # Detect input type
    input_type = detect_input_type(input_features)
    
    # If no intersect features provided, use input features
    if intersect_features is None:
        intersect_features = input_features
    
    # Define intersect operation for a batch
    def intersect_batch(batch, all_intersect_features):
        if input_type == "geopandas":
            return _intersect_geodataframe_batch(batch, all_intersect_features)
        elif input_type in ["shapely_list", "generic"]:
            return _intersect_geometry_batch(batch, all_intersect_features)
        else:
            raise ValueError(
                f"Cannot intersect features of type {type(input_features)}. "
                "Features must be a GeoDataFrame or list of geometries."
            )
    
    # Define merge function
    def merge_results(results):
        if input_type == "geopandas":
            return merge_geodataframe_results(results)
        elif input_type in ["shapely_list", "generic"]:
            return merge_list_results(results)
        return results
    
    # Process features in parallel using pairwise operation
    result = processor.process_pairwise(
        features1=input_features,
        features2=intersect_features,
        operation=intersect_batch,
        merge_function=merge_results
    )
    
    return result


def _intersect_geodataframe_batch(batch, intersect_features):
    """Intersect a batch of GeoDataFrame features."""
    import geopandas as gpd
    import pandas as pd
    
    results = []
    
    for idx1, row1 in batch.iterrows():
        geom1 = row1.geometry
        
        # Check intersection with each feature in intersect_features
        for idx2, row2 in intersect_features.iterrows():
            geom2 = row2.geometry
            
            # Skip self-intersection using index comparison
            # Note: This works for both same and different GeoDataFrames
            if idx1 == idx2:
                try:
                    # Additional check: are they the same geometry?
                    if geom1.equals(geom2):
                        continue
                except Exception:
                    # If comparison fails, skip this pair
                    continue
            
            if geom1.intersects(geom2):
                try:
                    intersection = geom1.intersection(geom2)
                    if not intersection.is_empty:
                        # Create result record combining attributes from both
                        result_dict = {}
                        
                        # Add attributes from first feature with suffix
                        for col in batch.columns:
                            if col != 'geometry':
                                result_dict[f'{col}_1'] = row1[col]
                        
                        # Add attributes from second feature with suffix
                        for col in intersect_features.columns:
                            if col != 'geometry':
                                result_dict[f'{col}_2'] = row2[col]
                        
                        result_dict['geometry'] = intersection
                        results.append(result_dict)
                except Exception:
                    # Skip invalid intersections
                    pass
    
    if results:
        return gpd.GeoDataFrame(results, crs=batch.crs if hasattr(batch, 'crs') else None)
    else:
        return gpd.GeoDataFrame()


def _intersect_geometry_batch(batch, intersect_geometries):
    """Intersect a batch of geometries."""
    results = []
    
    # Convert to list if needed
    if not isinstance(intersect_geometries, list):
        try:
            intersect_geometries = list(intersect_geometries)
        except TypeError:
            intersect_geometries = [intersect_geometries]
    
    for i, geom1 in enumerate(batch):
        for j, geom2 in enumerate(intersect_geometries):
            # Skip self-intersection
            if i == j and batch is intersect_geometries:
                continue
            
            try:
                if geom1.intersects(geom2):
                    intersection = geom1.intersection(geom2)
                    if not intersection.is_empty:
                        results.append(intersection)
            except Exception:
                # Skip invalid intersections
                pass
    
    return results
