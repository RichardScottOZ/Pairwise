"""
Pairwise clip implementation.

This module provides the pairwise_clip function, similar to ESRI's
Pairwise Clip tool, which extracts input features that fall within
clip features using parallel processing.
"""

from typing import Any, Optional

from .config import ParallelConfig
from .core import PairwiseProcessor
from .utils import detect_input_type, merge_geodataframe_results, merge_list_results


def pairwise_clip(
    input_features: Any,
    clip_features: Any,
    config: Optional[ParallelConfig] = None
) -> Any:
    """
    Extract input features that fall within clip features using parallel processing.
    
    This function mimics ESRI's Pairwise Clip tool, dividing the input
    features into batches and clipping them in parallel across multiple
    CPU cores for improved performance on large datasets.
    
    Parameters
    ----------
    input_features : Any
        Input features to clip. Can be:
        - GeoDataFrame (geopandas)
        - List of geometries (shapely)
        - Any iterable of geometric features
    clip_features : Any
        Features defining the clip boundary. Can be:
        - GeoDataFrame (geopandas)
        - Single geometry (shapely)
        - List of geometries (shapely)
    config : ParallelConfig, optional
        Configuration for parallel processing. If None, uses all available cores.
    
    Returns
    -------
    Any
        Clipped features. Type matches input type when possible.
        - GeoDataFrame input returns GeoDataFrame
        - List input returns list
    
    Examples
    --------
    >>> import geopandas as gpd
    >>> from shapely.geometry import Point, box
    >>> gdf = gpd.GeoDataFrame(geometry=[Point(0, 0), Point(5, 5)])
    >>> clip_geom = box(0, 0, 3, 3)
    >>> clipped = pairwise_clip(gdf, clip_geom)
    
    >>> # Use specific number of processes
    >>> config = ParallelConfig(factor=4)
    >>> clipped = pairwise_clip(gdf, clip_geom, config=config)
    """
    # Initialize processor
    processor = PairwiseProcessor(config)
    
    # Detect input type
    input_type = detect_input_type(input_features)
    
    # Get clip geometry union
    clip_geom = _get_clip_geometry(clip_features)
    
    # Define clip operation for a batch
    def clip_batch(batch):
        if input_type == "geopandas":
            # GeoDataFrame batch
            import geopandas as gpd
            batch_copy = batch.copy()
            # Clip geometries
            batch_copy['geometry'] = batch_copy.geometry.intersection(clip_geom)
            # Remove empty geometries
            batch_copy = batch_copy[~batch_copy.geometry.is_empty]
            return batch_copy
        elif input_type == "shapely_list":
            # List of shapely geometries
            clipped = []
            for geom in batch:
                try:
                    result = geom.intersection(clip_geom)
                    if not result.is_empty:
                        clipped.append(result)
                except Exception:
                    # Skip geometries that can't be clipped
                    pass
            return clipped
        else:
            # Generic case - try to clip each item
            try:
                clipped = []
                for item in batch:
                    result = item.intersection(clip_geom)
                    if not result.is_empty:
                        clipped.append(result)
                return clipped
            except AttributeError:
                raise ValueError(
                    f"Cannot clip features of type {type(input_features)}. "
                    "Features must support .intersection() method or be a GeoDataFrame."
                )
    
    # Define merge function
    def merge_results(results):
        if input_type == "geopandas":
            return merge_geodataframe_results(results)
        elif input_type in ["shapely_list", "generic"]:
            return merge_list_results(results)
        return results
    
    # Process features in parallel
    result = processor.process_features(
        features=input_features,
        operation=clip_batch,
        merge_function=merge_results
    )
    
    return result


def _get_clip_geometry(clip_features):
    """
    Extract or create a unified clip geometry.
    
    Parameters
    ----------
    clip_features : Any
        Clip features (GeoDataFrame, geometry, or list)
    
    Returns
    -------
    Geometry
        Unified clip geometry
    """
    # Check if it's a GeoDataFrame
    if hasattr(clip_features, 'geometry') and hasattr(clip_features.geometry, 'unary_union'):
        return clip_features.geometry.unary_union
    
    # Check if it's a list/iterable of geometries
    if hasattr(clip_features, '__iter__') and not hasattr(clip_features, 'geom_type'):
        try:
            from shapely.ops import unary_union
            return unary_union(list(clip_features))
        except Exception:
            pass
    
    # Assume it's a single geometry
    return clip_features
