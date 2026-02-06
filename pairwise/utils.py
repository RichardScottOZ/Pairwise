"""
Utility functions shared across pairwise operations.

This module provides common functionality used by multiple pairwise operations,
including input type detection and result merging.
"""

from typing import Any


def detect_input_type(features: Any) -> str:
    """
    Detect the type of input features.
    
    Parameters
    ----------
    features : Any
        Input features
    
    Returns
    -------
    str
        Type identifier: "geopandas", "shapely_list", or "generic"
    """
    # Check for GeoDataFrame
    type_name = type(features).__name__
    module_name = type(features).__module__
    
    if "GeoDataFrame" in type_name and "geopandas" in module_name:
        return "geopandas"
    
    # Check if it's a list/iterable of shapely geometries
    try:
        if hasattr(features, '__iter__') and len(features) > 0:
            first_item = features[0] if hasattr(features, '__getitem__') else next(iter(features))
            if hasattr(first_item, 'buffer') and 'shapely' in type(first_item).__module__:
                return "shapely_list"
    except (StopIteration, IndexError, TypeError):
        pass
    
    return "generic"


def merge_geodataframe_results(results, dissolve=False, dissolve_by=None):
    """
    Merge GeoDataFrame results from parallel processing.
    
    Parameters
    ----------
    results : list
        List of GeoDataFrame batches
    dissolve : bool, optional
        Whether to dissolve results
    dissolve_by : str or list, optional
        Field(s) to dissolve by
    
    Returns
    -------
    GeoDataFrame
        Merged results
    """
    import pandas as pd
    
    merged = pd.concat(results, ignore_index=True)
    
    if dissolve:
        if dissolve_by:
            merged = merged.dissolve(by=dissolve_by)
        else:
            merged = merged.dissolve()
    
    return merged


def merge_list_results(results):
    """
    Merge list results from parallel processing.
    
    Parameters
    ----------
    results : list
        List of result lists
    
    Returns
    -------
    list
        Flattened results
    """
    return [item for sublist in results for item in sublist]
