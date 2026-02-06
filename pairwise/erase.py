"""
Pairwise erase implementation.

This module provides the pairwise_erase function, similar to ESRI's
Pairwise Erase tool, which removes portions of input features that
overlap with erase features using parallel processing.
"""

from typing import Any, Optional

from .config import ParallelConfig
from .core import PairwiseProcessor
from .utils import detect_input_type, merge_geodataframe_results, merge_list_results


def pairwise_erase(
    input_features: Any,
    erase_features: Any,
    config: Optional[ParallelConfig] = None
) -> Any:
    """
    Remove portions of input features that overlap with erase features using parallel processing.
    
    This function mimics ESRI's Pairwise Erase tool, dividing the input
    features into batches and erasing them in parallel across multiple
    CPU cores for improved performance on large datasets.
    
    Parameters
    ----------
    input_features : Any
        Input features to erase from. Can be:
        - GeoDataFrame (geopandas)
        - List of geometries (shapely)
    erase_features : Any
        Features defining areas to erase. Can be:
        - GeoDataFrame (geopandas)
        - Single geometry (shapely)
        - List of geometries (shapely)
    config : ParallelConfig, optional
        Configuration for parallel processing. If None, uses all available cores.
    
    Returns
    -------
    Any
        Erased features. Type matches input type when possible.
        - GeoDataFrame input returns GeoDataFrame
        - List input returns list
    
    Examples
    --------
    >>> import geopandas as gpd
    >>> from shapely.geometry import box
    >>> gdf = gpd.GeoDataFrame(geometry=[box(0,0,3,3)])
    >>> erase_geom = box(1, 1, 2, 2)
    >>> erased = pairwise_erase(gdf, erase_geom)
    
    >>> # Use specific number of processes
    >>> config = ParallelConfig(factor=4)
    >>> erased = pairwise_erase(gdf, erase_geom, config=config)
    """
    # Initialize processor
    processor = PairwiseProcessor(config)
    
    # Detect input type
    input_type = detect_input_type(input_features)
    
    # Get erase geometry union
    erase_geom = _get_erase_geometry(erase_features)
    
    # Define erase operation for a batch
    def erase_batch(batch):
        if input_type == "geopandas":
            # GeoDataFrame batch
            import geopandas as gpd
            batch_copy = batch.copy()
            # Erase geometries (difference operation)
            batch_copy['geometry'] = batch_copy.geometry.difference(erase_geom)
            # Remove empty geometries
            batch_copy = batch_copy[~batch_copy.geometry.is_empty]
            return batch_copy
        elif input_type == "shapely_list":
            # List of shapely geometries
            erased = []
            for geom in batch:
                try:
                    result = geom.difference(erase_geom)
                    if not result.is_empty:
                        erased.append(result)
                except Exception:
                    # Skip geometries that can't be erased
                    pass
            return erased
        else:
            # Generic case - try to erase each item
            try:
                erased = []
                for item in batch:
                    result = item.difference(erase_geom)
                    if not result.is_empty:
                        erased.append(result)
                return erased
            except AttributeError:
                raise ValueError(
                    f"Cannot erase features of type {type(input_features)}. "
                    "Features must support .difference() method or be a GeoDataFrame."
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
        operation=erase_batch,
        merge_function=merge_results
    )
    
    return result


def _get_erase_geometry(erase_features):
    """
    Extract or create a unified erase geometry.
    
    Parameters
    ----------
    erase_features : Any
        Erase features (GeoDataFrame, geometry, or list)
    
    Returns
    -------
    Geometry
        Unified erase geometry
    """
    # Check if it's a GeoDataFrame
    if hasattr(erase_features, 'geometry') and hasattr(erase_features.geometry, 'unary_union'):
        return erase_features.geometry.unary_union
    
    # Check if it's a list/iterable of geometries
    if hasattr(erase_features, '__iter__') and not hasattr(erase_features, 'geom_type'):
        try:
            from shapely.ops import unary_union
            return unary_union(list(erase_features))
        except Exception:
            pass
    
    # Assume it's a single geometry
    return erase_features
