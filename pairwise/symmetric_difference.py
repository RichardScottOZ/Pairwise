"""
Pairwise symmetric difference implementation.

Provides ``pairwise_symmetric_difference``, computing the non-overlapping
portions of two feature layers using parallel spatial-indexed erase operations.
"""

from __future__ import annotations

from typing import Any

from .config import ParallelConfig
from .core import ProgressCallback
from .erase import ErrorPolicy, pairwise_erase
from .utils import (
    detect_input_type,
    empty_geodataframe_like,
    extract_geometries,
    get_geometry_column,
    validate_crs_match,
)


def pairwise_symmetric_difference(
    features1: Any,
    features2: Any,
    config: ParallelConfig | None = None,
    keep_geom_type: bool | str | None = False,
    suffixes: tuple[str, str] = ("_1", "_2"),
    on_error: ErrorPolicy = "raise",
    progress_callback: ProgressCallback | None = None,
) -> Any:
    """
    Compute the symmetric difference (XOR overlay) between two feature sets in parallel.

    Returns features or portions of features that belong to ``features1`` OR
    ``features2``, excluding all areas where the two layers overlap.

    Parameters
    ----------
    features1 : GeoDataFrame or Sequence[BaseGeometry]
        First feature layer.
    features2 : GeoDataFrame or Sequence[BaseGeometry]
        Second feature layer.
    config : ParallelConfig, optional
        Parallel processing configuration.
    keep_geom_type : bool or {'point', 'line', 'polygon'}, default False
        Filter resulting geometries to preserve input dimension.
    suffixes : tuple of (str, str), default ('_1', '_2')
        Column name suffixes for attributes from ``features1`` and ``features2``.
    on_error : {'raise', 'warn', 'ignore'}, default 'raise'
        How to handle geometry/topology exceptions.
    progress_callback : Callable[[int, int], None], optional
        Optional progress callback forwarded to the first erase stage.

    Returns
    -------
    GeoDataFrame or list
        Symmetric difference matching the container type of ``features1``.
    """
    input_type = detect_input_type(features1)

    if input_type == "geopandas":
        import geopandas as gpd
        import pandas as pd

        geom_col1 = get_geometry_column(features1)
        if not isinstance(features2, gpd.GeoDataFrame):
            geoms2 = extract_geometries(features2)
            gdf2 = gpd.GeoDataFrame(geometry=geoms2, crs=features1.crs)
            geom_col2 = "geometry"
        else:
            validate_crs_match(
                features1, features2, "pairwise_symmetric_difference"
            )
            gdf2 = features2
            geom_col2 = get_geometry_column(gdf2)

        suf1, suf2 = suffixes
        cols1 = [c for c in features1.columns if c != geom_col1]
        cols2 = [c for c in gdf2.columns if c != geom_col2]
        out_cols = (
            [f"{c}{suf1}" for c in cols1]
            + [f"{c}{suf2}" for c in cols2]
            + [geom_col1]
        )
        template = empty_geodataframe_like(
            features1, columns=out_cols, geometry_column=geom_col1
        )

        if len(features1) == 0 and len(gdf2) == 0:
            return template

        left_only = pairwise_erase(
            features1,
            gdf2,
            config=config,
            keep_geom_type=keep_geom_type,
            on_error=on_error,
            progress_callback=progress_callback,
        )
        right_only = pairwise_erase(
            gdf2,
            features1,
            config=config,
            keep_geom_type=keep_geom_type,
            on_error=on_error,
        )

        parts: list[Any] = []
        if len(left_only) > 0:
            parts.append(
                left_only.rename(columns={c: f"{c}{suf1}" for c in cols1})
            )
        if len(right_only) > 0:
            rename_map = {c: f"{c}{suf2}" for c in cols2}
            if geom_col2 != geom_col1:
                rename_map[geom_col2] = geom_col1
            right_renamed = right_only.rename(columns=rename_map)
            if geom_col2 != geom_col1:
                right_renamed = right_renamed.set_geometry(geom_col1)
            parts.append(right_renamed)

        if not parts:
            return template

        combined = pd.concat(parts, ignore_index=True, sort=False)
        for col in out_cols:
            if col not in combined.columns:
                combined[col] = None
        combined = combined[out_cols]
        return gpd.GeoDataFrame(combined, geometry=geom_col1, crs=features1.crs)

    # Sequence / Shapely list
    geoms1 = list(features1)
    geoms2 = extract_geometries(features2)
    left_list = pairwise_erase(
        geoms1,
        geoms2,
        config=config,
        keep_geom_type=keep_geom_type,
        on_error=on_error,
        progress_callback=progress_callback,
    )
    right_list = pairwise_erase(
        geoms2,
        geoms1,
        config=config,
        keep_geom_type=keep_geom_type,
        on_error=on_error,
    )
    return left_list + right_list
