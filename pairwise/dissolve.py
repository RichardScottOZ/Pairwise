"""
Pairwise dissolve implementation.

This module provides the pairwise_dissolve function, similar to ESRI's
Pairwise Dissolve tool, which aggregates features based on attributes
using parallel processing.
"""

from typing import Any, Optional, Union, List

from .config import ParallelConfig
from .core import PairwiseProcessor
from .utils import detect_input_type


def pairwise_dissolve(
    features: Any,
    by: Optional[Union[str, List[str]]] = None,
    aggfunc: str = 'first',
    config: Optional[ParallelConfig] = None
) -> Any:
    """
    Aggregate features based on attributes using parallel processing.
    
    This function mimics ESRI's Pairwise Dissolve tool, dividing the input
    features into batches and dissolving them in parallel across multiple
    CPU cores for improved performance on large datasets.
    
    Parameters
    ----------
    features : Any
        Input features to dissolve. Can be:
        - GeoDataFrame (geopandas)
        - List of geometries (shapely)
    by : str or list of str, optional
        Field name(s) to dissolve by. If None, dissolves all features into one.
    aggfunc : str or dict, default 'first'
        Aggregation function for non-geometry columns.
        Can be 'first', 'last', 'sum', 'mean', 'min', 'max', etc.
    config : ParallelConfig, optional
        Configuration for parallel processing. If None, uses all available cores.
    
    Returns
    -------
    Any
        Dissolved features. Type matches input type when possible.
        - GeoDataFrame input returns GeoDataFrame
        - List input returns list with dissolved geometries
    
    Examples
    --------
    >>> import geopandas as gpd
    >>> from shapely.geometry import box
    >>> gdf = gpd.GeoDataFrame({
    ...     'category': ['A', 'A', 'B'],
    ...     'geometry': [box(0,0,1,1), box(1,0,2,1), box(0,1,1,2)]
    ... })
    >>> dissolved = pairwise_dissolve(gdf, by='category')
    
    >>> # Dissolve all into one
    >>> dissolved_all = pairwise_dissolve(gdf)
    """
    # Detect input type
    input_type = detect_input_type(features)
    
    if input_type == "geopandas":
        return _dissolve_geodataframe(features, by, aggfunc, config)
    elif input_type in ["shapely_list", "generic"]:
        return _dissolve_geometries(features, config)
    else:
        raise ValueError(
            f"Cannot dissolve features of type {type(features)}. "
            "Features must be a GeoDataFrame or list of geometries."
        )


def _dissolve_geodataframe(features, by, aggfunc, config):
    """Dissolve GeoDataFrame features."""
    import geopandas as gpd
    import pandas as pd
    
    if by is None:
        # Dissolve all features into one
        # For parallel processing, we can't really parallelize a full dissolve
        # So we do it in a single operation
        return features.dissolve(aggfunc=aggfunc)
    
    # Initialize processor
    processor = PairwiseProcessor(config)
    
    # Group by the dissolve field(s)
    if isinstance(by, str):
        by_list = [by]
    else:
        by_list = list(by)
    
    # Get unique values for grouping
    unique_groups = features.groupby(by_list).size().reset_index()[by_list]
    
    # Define dissolve operation for a batch of groups
    def dissolve_batch(batch_groups):
        results = []
        for _, group_values in batch_groups.iterrows():
            # Create filter for this group
            mask = pd.Series([True] * len(features))
            for col in by_list:
                mask &= (features[col] == group_values[col])
            
            # Get features for this group
            group_features = features[mask]
            
            if len(group_features) > 0:
                # Dissolve this group
                dissolved = group_features.dissolve(aggfunc=aggfunc)
                # Add back the grouping columns
                for col in by_list:
                    dissolved[col] = group_values[col]
                results.append(dissolved)
        
        if results:
            return pd.concat(results)
        else:
            return gpd.GeoDataFrame()
    
    # Define merge function
    def merge_results(results):
        valid_results = [r for r in results if len(r) > 0]
        if valid_results:
            return pd.concat(valid_results, ignore_index=True)
        else:
            return gpd.GeoDataFrame()
    
    # Process in parallel
    result = processor.process_features(
        features=unique_groups,
        operation=dissolve_batch,
        merge_function=merge_results
    )
    
    return result


def _dissolve_geometries(geometries, config=None):
    """
    Dissolve a list of geometries into one.
    
    Note: config parameter is accepted for API consistency but not used.
    Geometry list dissolve uses a simple unary_union which cannot be
    meaningfully parallelized.
    """
    try:
        from shapely.ops import unary_union
        # For simple geometry list, just union all
        return [unary_union(list(geometries))]
    except ImportError:
        raise ImportError("shapely is required for dissolving geometry lists")
