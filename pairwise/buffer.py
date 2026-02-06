"""
Pairwise buffer implementation.

This module provides the pairwise_buffer function, similar to ESRI's
Pairwise Buffer tool, which creates buffer polygons around features
using parallel processing.
"""

from typing import Any, Optional, Union
import warnings

from .config import ParallelConfig
from .core import PairwiseProcessor


def pairwise_buffer(
    features: Any,
    distance: Union[float, int],
    config: Optional[ParallelConfig] = None,
    dissolve: bool = False,
    **kwargs
) -> Any:
    """
    Create buffer polygons around features using parallel processing.
    
    This function mimics ESRI's Pairwise Buffer tool, dividing the input
    features into batches and processing them in parallel across multiple
    CPU cores for improved performance on large datasets.
    
    Parameters
    ----------
    features : Any
        Input features to buffer. Can be:
        - GeoDataFrame (geopandas)
        - List of geometries (shapely)
        - Any iterable of geometric features
    distance : float or int
        Buffer distance in the units of the feature's coordinate system
    config : ParallelConfig, optional
        Configuration for parallel processing. If None, uses all available cores.
    dissolve : bool, default False
        Whether to dissolve overlapping buffers into single features
    **kwargs : dict
        Additional keyword arguments passed to the buffer operation.
        Common options include:
        - resolution: Number of segments per circle quadrant (for shapely)
        - cap_style: Buffer cap style (for shapely)
        - join_style: Buffer join style (for shapely)
    
    Returns
    -------
    Any
        Buffered features. Type matches input type when possible.
        - GeoDataFrame input returns GeoDataFrame
        - List input returns list
    
    Examples
    --------
    >>> import geopandas as gpd
    >>> from shapely.geometry import Point
    >>> gdf = gpd.GeoDataFrame(geometry=[Point(0, 0), Point(1, 1)])
    >>> buffered = pairwise_buffer(gdf, distance=1.0)
    
    >>> # Use specific number of processes
    >>> config = ParallelConfig(factor=4)
    >>> buffered = pairwise_buffer(gdf, distance=1.0, config=config)
    
    >>> # Use 50% of available cores
    >>> config = ParallelConfig(factor=0.5)
    >>> buffered = pairwise_buffer(gdf, distance=1.0, config=config)
    """
    # Initialize processor
    processor = PairwiseProcessor(config)
    
    # Detect input type
    input_type = _detect_input_type(features)
    
    # Define buffer operation for a batch
    def buffer_batch(batch):
        if input_type == "geopandas":
            # GeoDataFrame batch
            import geopandas as gpd
            batch_copy = batch.copy()
            batch_copy['geometry'] = batch_copy.geometry.buffer(distance, **kwargs)
            return batch_copy
        elif input_type == "shapely_list":
            # List of shapely geometries
            return [geom.buffer(distance, **kwargs) for geom in batch]
        else:
            # Generic case - try to buffer each item
            try:
                return [item.buffer(distance, **kwargs) for item in batch]
            except AttributeError:
                raise ValueError(
                    f"Cannot buffer features of type {type(features)}. "
                    "Features must support .buffer() method or be a GeoDataFrame."
                )
    
    # Define merge function
    def merge_results(results):
        if input_type == "geopandas":
            import geopandas as gpd
            import pandas as pd
            merged = pd.concat(results, ignore_index=True)
            if dissolve:
                # Dissolve all buffers into single geometry
                merged = merged.dissolve()
            return merged
        elif input_type in ["shapely_list", "generic"]:
            # Flatten list of lists
            merged = [item for sublist in results for item in sublist]
            return merged
        return results
    
    # Process features in parallel
    result = processor.process_features(
        features=features,
        operation=buffer_batch,
        merge_function=merge_results
    )
    
    return result


def _detect_input_type(features: Any) -> str:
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
