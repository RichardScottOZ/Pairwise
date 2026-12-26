"""
Utility functions shared across pairwise operations.

Provides input type detection, CRS validation, geometry extraction,
geometry-type filtering, and schema-preserving result merging.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

_GEOM_TYPE_GROUPS = {
    "point": {"Point", "MultiPoint"},
    "line": {"LineString", "MultiLineString", "LinearRing"},
    "polygon": {"Polygon", "MultiPolygon"},
}


def detect_input_type(features: Any) -> str:
    """
    Detect the type of input features.

    Parameters
    ----------
    features : Any
        Input features.

    Returns
    -------
    str
        Type identifier: ``"geopandas"``, ``"shapely_list"``, or ``"generic"``.
    """
    type_name = type(features).__name__
    module_name = type(features).__module__

    if "GeoDataFrame" in type_name and "geopandas" in module_name:
        return "geopandas"

    try:
        if hasattr(features, "__iter__") and not hasattr(features, "geom_type"):
            if hasattr(features, "__len__") and len(features) == 0:
                return "generic"
            first_item = (
                features[0]
                if hasattr(features, "__getitem__")
                else next(iter(features))
            )
            if first_item is not None and (
                hasattr(first_item, "geom_type")
                and "shapely" in type(first_item).__module__
            ):
                return "shapely_list"
    except (StopIteration, IndexError, TypeError, KeyError):
        pass

    return "generic"


def get_geometry_column(gdf: Any) -> str:
    """Return the active geometry column name for a GeoDataFrame."""
    return gdf.geometry.name


def empty_geodataframe_like(
    template: Any,
    columns: Sequence[str] | None = None,
    geometry_column: str | None = None,
) -> Any:
    """
    Create an empty GeoDataFrame preserving CRS, geometry column, and schema.
    """
    import geopandas as gpd
    import pandas as pd

    geom_col = geometry_column or (
        get_geometry_column(template) if template is not None else "geometry"
    )
    crs = getattr(template, "crs", None) if template is not None else None

    if columns is None and template is not None:
        cols = list(template.columns)
    elif columns is not None:
        cols = list(columns)
        if geom_col not in cols:
            cols.append(geom_col)
    else:
        cols = [geom_col]

    data = {col: pd.Series(dtype="object") for col in cols}
    return gpd.GeoDataFrame(data, geometry=geom_col, crs=crs)


def validate_crs_match(
    features1: Any, features2: Any, operation: str = "operation"
) -> None:
    """
    Validate CRS compatibility between two feature collections.

    Raises ``ValueError`` if both define a CRS and they differ.
    Emits a ``UserWarning`` if only one defines a CRS.
    """
    crs1 = getattr(features1, "crs", None)
    crs2 = getattr(features2, "crs", None)

    if crs1 is not None and crs2 is not None:
        if crs1 != crs2:
            raise ValueError(
                f"CRS mismatch in {operation}: input_features has CRS {crs1!r}, "
                f"but overlay features have CRS {crs2!r}. "
                "Reproject one layer with .to_crs() before calling this operation."
            )
    elif (crs1 is None) != (crs2 is None):
        # Only warn when both inputs look like GeoDataFrames / GeoSeries
        if hasattr(features1, "crs") and hasattr(features2, "crs"):
            warnings.warn(
                f"CRS mismatch in {operation}: one input has a CRS defined "
                f"({crs1 or crs2!r}) and the other has crs=None. Proceeding "
                "assuming identical coordinate systems.",
                UserWarning,
                stacklevel=3,
            )


def warn_if_geographic_crs(features: Any, operation: str = "operation") -> None:
    """Warn when distance-based operations are called on a geographic (degree) CRS."""
    crs = getattr(features, "crs", None)
    if crs is not None and getattr(crs, "is_geographic", False):
        warnings.warn(
            f"{operation} called on a GeoDataFrame with a geographic CRS "
            f"({crs}). Distance/tolerance values are interpreted in degrees, "
            "not linear units. Consider reprojecting to a projected CRS first.",
            UserWarning,
            stacklevel=3,
        )


def extract_geometries(features: Any) -> list[Any]:
    """
    Extract a list of non-empty Shapely geometries from a GeoDataFrame,
    GeoSeries, single geometry, or iterable of geometries.
    """
    if features is None:
        return []

    # Single Shapely geometry (geom_type is a str, unlike GeoDataFrame/GeoSeries)
    if isinstance(getattr(features, "geom_type", None), str):
        return [] if features.is_empty else [features]

    # GeoDataFrame or GeoSeries
    if hasattr(features, "geometry"):
        geoms = features.geometry
        return [g for g in geoms if g is not None and not g.is_empty]

    # Iterable of geometries
    if hasattr(features, "__iter__"):
        return [g for g in features if g is not None and not g.is_empty]

    return [features]


def union_geometries(geometries: Sequence[Any]) -> Any:
    """
    Compute the geometric union of a sequence of Shapely geometries,
    using Shapely 2.x ``union_all`` when available.
    """
    import shapely

    valid = [g for g in geometries if g is not None and not g.is_empty]
    if not valid:
        from shapely.geometry import GeometryCollection

        return GeometryCollection()

    if hasattr(shapely, "union_all"):
        return shapely.union_all(valid)

    from shapely.ops import unary_union

    return unary_union(valid)


def geom_dimension_group(geom: Any) -> str | None:
    """Map a Shapely geometry to 'point', 'line', or 'polygon'."""
    if geom is None or geom.is_empty:
        return None
    gtype = geom.geom_type
    for group, types in _GEOM_TYPE_GROUPS.items():
        if gtype in types:
            return group
    return None


def filter_geometry_by_type(
    geom: Any, target_group: str | None
) -> Any:
    """
    Filter a geometry (including GeometryCollection) to keep only components
    matching ``target_group`` ('point', 'line', or 'polygon').
    Returns None if nothing matches.
    """
    if geom is None or geom.is_empty:
        return None
    if target_group is None:
        return geom

    allowed = _GEOM_TYPE_GROUPS.get(target_group)
    if allowed is None:
        raise ValueError(
            f"Invalid geometry type filter {target_group!r}. "
            "Expected 'point', 'line', or 'polygon'."
        )

    if geom.geom_type in allowed:
        return geom

    if geom.geom_type == "GeometryCollection":
        matching = [part for part in geom.geoms if part.geom_type in allowed]
        if not matching:
            return None
        if len(matching) == 1:
            return matching[0]
        return union_geometries(matching)

    return None


def merge_geodataframe_results(
    results: list[Any],
    dissolve: bool = False,
    dissolve_by: str | list[str] | None = None,
    aggfunc: Any = "first",
    template: Any = None,
) -> Any:
    """
    Merge GeoDataFrame results from parallel processing while preserving
    CRS, columns, and active geometry column name even when empty.
    """
    import geopandas as gpd
    import pandas as pd

    non_empty = [r for r in results if r is not None and len(r) > 0]

    if not non_empty:
        if template is not None:
            return empty_geodataframe_like(template)
        # Try to recover schema from an empty batch if one exists
        for r in results:
            if r is not None and hasattr(r, "geometry"):
                return empty_geodataframe_like(r)
        return gpd.GeoDataFrame(geometry=[])

    merged = pd.concat(non_empty, ignore_index=True)

    # Ensure result remains a GeoDataFrame with proper active geometry and CRS
    geom_col = (
        get_geometry_column(template)
        if template is not None and get_geometry_column(template) in merged.columns
        else (
            get_geometry_column(non_empty[0])
            if hasattr(non_empty[0], "geometry")
            else "geometry"
        )
    )
    crs = (
        getattr(template, "crs", None)
        if template is not None
        else getattr(non_empty[0], "crs", None)
    )
    if not isinstance(merged, gpd.GeoDataFrame):
        merged = gpd.GeoDataFrame(merged, geometry=geom_col, crs=crs)
    else:
        if merged.geometry.name != geom_col and geom_col in merged.columns:
            merged = merged.set_geometry(geom_col)
        if merged.crs is None and crs is not None:
            merged = merged.set_crs(crs)

    if dissolve:
        if dissolve_by is not None:
            merged = merged.dissolve(by=dissolve_by, aggfunc=aggfunc)
        else:
            merged = merged.dissolve(aggfunc=aggfunc)

    return merged


def merge_list_results(results: list[Any], dissolve: bool = False) -> list[Any]:
    """
    Merge list results from parallel processing.

    Parameters
    ----------
    results : list
        List of result lists.
    dissolve : bool, default False
        If True, union all resulting geometries into a single geometry.

    Returns
    -------
    list
        Flattened (and optionally dissolved) results.
    """
    flat = [item for sublist in results for item in sublist]
    if dissolve and flat:
        unioned = union_geometries(flat)
        return [] if unioned.is_empty else [unioned]
    return flat
