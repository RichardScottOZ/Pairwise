"""
Pairwise integrate implementation.

This module provides the pairwise_integrate function, similar to ESRI's
Pairwise Integrate tool, which adjusts feature vertices within a tolerance
for geometric alignment using parallel processing.
"""

from typing import Any, Optional

from .config import ParallelConfig
from .core import PairwiseProcessor
from .utils import detect_input_type, merge_geodataframe_results, merge_list_results


def pairwise_integrate(
    features: Any,
    tolerance: float,
    config: Optional[ParallelConfig] = None
) -> Any:
    """
    Adjust feature vertices within tolerance for geometric alignment using parallel processing.
    
    This function mimics ESRI's Pairwise Integrate tool, dividing the input
    features into batches and integrating them in parallel across multiple
    CPU cores for improved performance on large datasets.
    
    Integration snaps vertices that are within the specified tolerance distance
    to create geometric alignment between features.
    
    Parameters
    ----------
    features : Any
        Input features to integrate. Can be:
        - GeoDataFrame (geopandas)
        - List of geometries (shapely)
    tolerance : float
        Distance tolerance for snapping vertices together
    config : ParallelConfig, optional
        Configuration for parallel processing. If None, uses all available cores.
    
    Returns
    -------
    Any
        Integrated features with adjusted vertices. Type matches input type.
        - GeoDataFrame input returns GeoDataFrame
        - List input returns list
    
    Examples
    --------
    >>> import geopandas as gpd
    >>> from shapely.geometry import LineString
    >>> gdf = gpd.GeoDataFrame(geometry=[
    ...     LineString([(0, 0), (1, 0)]),
    ...     LineString([(1.001, 0), (2, 0)])
    ... ])
    >>> integrated = pairwise_integrate(gdf, tolerance=0.01)
    
    Notes
    -----
    This is a simplified implementation that snaps nearby vertices.
    The full ESRI implementation includes more sophisticated topology rules.
    """
    # Initialize processor
    processor = PairwiseProcessor(config)
    
    # Detect input type
    input_type = detect_input_type(features)
    
    # Define integrate operation for a batch
    def integrate_batch(batch, all_features):
        if input_type == "geopandas":
            return _integrate_geodataframe_batch(batch, all_features, tolerance)
        elif input_type in ["shapely_list", "generic"]:
            return _integrate_geometry_batch(batch, all_features, tolerance)
        else:
            raise ValueError(
                f"Cannot integrate features of type {type(features)}. "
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
        features1=features,
        features2=features,
        operation=integrate_batch,
        merge_function=merge_results
    )
    
    return result


def _integrate_geodataframe_batch(batch, all_features, tolerance):
    """Integrate a batch of GeoDataFrame features."""
    import geopandas as gpd
    
    batch_copy = batch.copy()
    
    for idx, row in batch_copy.iterrows():
        geom = row.geometry
        # Snap geometry to nearby features
        snapped = _snap_geometry(geom, all_features.geometry, tolerance)
        batch_copy.at[idx, 'geometry'] = snapped
    
    return batch_copy


def _integrate_geometry_batch(batch, all_geometries, tolerance):
    """Integrate a batch of geometries."""
    results = []
    
    # Convert to list if needed
    if not isinstance(all_geometries, list):
        try:
            all_geometries = list(all_geometries)
        except TypeError:
            all_geometries = [all_geometries]
    
    for geom in batch:
        snapped = _snap_geometry(geom, all_geometries, tolerance)
        results.append(snapped)
    
    return results


def _snap_geometry(geom, reference_geometries, tolerance):
    """
    Snap a geometry's vertices to nearby reference geometries.
    
    This is a simplified snapping implementation compared to ESRI's Integrate:
    - Uses Shapely's snap function for vertex alignment
    - Does not implement full topology rules
    - Does not create clusters or rank features
    - May not handle all edge cases that ESRI's implementation covers
    
    For production topology work, consider using a full topology engine.
    """
    try:
        from shapely.ops import snap
        
        # Try to snap to each reference geometry
        result = geom
        for ref_geom in reference_geometries:
            if geom != ref_geom and hasattr(ref_geom, 'distance'):
                try:
                    # Check if geometries are close enough
                    if geom.distance(ref_geom) < tolerance:
                        result = snap(result, ref_geom, tolerance)
                except Exception:
                    continue
        
        return result
    except ImportError:
        # If snap is not available, return original geometry
        return geom
    except Exception:
        # If snapping fails, return original geometry
        return geom
