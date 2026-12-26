"""
Pairwise dissolve implementation.

Provides ``pairwise_dissolve``, inspired by ESRI's Pairwise Dissolve tool,
aggregating features based on attributes (or globally) using two-stage
map-reduce parallel processing.
"""

from __future__ import annotations

from typing import Any

from .config import ParallelConfig
from .core import PairwiseProcessor, ProgressCallback
from .utils import (
    detect_input_type,
    empty_geodataframe_like,
    get_geometry_column,
    union_geometries,
)


class _DissolvePartitionWorker:
    """Picklable worker that dissolves a GeoDataFrame partition."""

    def __init__(
        self,
        by: list[str] | None,
        aggfunc: Any,
        geom_col: str,
    ) -> None:
        self.by = by
        self.aggfunc = aggfunc
        self.geom_col = geom_col

    def __call__(self, batch: Any) -> Any:
        if len(batch) == 0:
            return batch
        if self.by is None:
            return batch.dissolve(aggfunc=self.aggfunc)
        return batch.dissolve(by=self.by, aggfunc=self.aggfunc, dropna=False)


class _DissolveGroupChunkWorker:
    """Picklable worker that dissolves a list of pre-grouped GeoDataFrames."""

    def __init__(self, by: list[str], aggfunc: Any) -> None:
        self.by = by
        self.aggfunc = aggfunc

    def __call__(self, group_chunks: list[Any]) -> Any:
        import pandas as pd

        dissolved_parts = []
        for group_df in group_chunks:
            if len(group_df) == 0:
                continue
            dissolved = group_df.dissolve(
                by=self.by, aggfunc=self.aggfunc, dropna=False, as_index=False
            )
            dissolved_parts.append(dissolved)

        if not dissolved_parts:
            return None
        return pd.concat(dissolved_parts, ignore_index=True)


class _DissolveGeometryBatchWorker:
    """Picklable worker that unions a batch of Shapely geometries."""

    def __call__(self, batch: list[Any]) -> Any:
        return union_geometries(batch)


def pairwise_dissolve(
    features: Any,
    by: str | list[str] | None = None,
    aggfunc: Any = "first",
    config: ParallelConfig | None = None,
    split_multipart: bool = False,
    as_index: bool = False,
    progress_callback: ProgressCallback | None = None,
) -> Any:
    """
    Aggregate features based on attributes using parallel processing.

    - When ``by`` is provided, features are pre-grouped without duplicating
      the full dataset and group chunks are dissolved in parallel.
    - When ``by`` is None, a two-stage map-reduce union dissolves batches in
      parallel and then unions the partial results.

    Parameters
    ----------
    features : GeoDataFrame or Sequence[BaseGeometry]
        Input features to dissolve.
    by : str or list of str, optional
        Column name(s) to dissolve by. If None, dissolves all features into one.
    aggfunc : str, callable, or dict, default 'first'
        Aggregation function for non-geometry columns.
    config : ParallelConfig, optional
        Parallel processing configuration.
    split_multipart : bool, default False
        If True, explode multipart geometries into singlepart features
        (equivalent to ESRI's ``SINGLE_PART`` option).
    as_index : bool, default False
        If True and ``by`` is given, keep dissolve columns as the index
        (matching GeoPandas ``dissolve``); if False, keep them as columns.
    progress_callback : Callable[[int, int], None], optional
        Optional callback ``(completed_batches, total_batches)``.

    Returns
    -------
    GeoDataFrame or list
        Dissolved features matching the input container type.
    """
    input_type = detect_input_type(features)

    if input_type == "geopandas":
        return _dissolve_geodataframe(
            features=features,
            by=by,
            aggfunc=aggfunc,
            config=config,
            split_multipart=split_multipart,
            as_index=as_index,
            progress_callback=progress_callback,
        )
    if input_type in ("shapely_list", "generic"):
        return _dissolve_geometries(
            features,
            config=config,
            split_multipart=split_multipart,
            progress_callback=progress_callback,
        )

    raise ValueError(
        f"Cannot dissolve features of type {type(features).__name__}. "
        "Features must be a GeoDataFrame or iterable of geometries."
    )


def _dissolve_geodataframe(
    features: Any,
    by: str | list[str] | None,
    aggfunc: Any,
    config: ParallelConfig | None,
    split_multipart: bool,
    as_index: bool,
    progress_callback: ProgressCallback | None,
) -> Any:
    import geopandas as gpd
    import pandas as pd

    geom_col = get_geometry_column(features)
    crs = features.crs

    if len(features) == 0:
        return empty_geodataframe_like(features)

    processor = PairwiseProcessor(config)

    if by is None:
        # Map-reduce global dissolve: union geometries in parallel batches,
        # then compute the final geometry union and exact attribute aggregation.
        geoms = list(features[geom_col])
        partial_unions = processor.process_features(
            features=geoms,
            operation=_DissolveGeometryBatchWorker(),
            progress_callback=progress_callback,
        )
        final_geom = union_geometries(partial_unions)

        # Compute exact attribute aggregation via pandas on non-geometry columns
        non_geom_cols = [c for c in features.columns if c != geom_col]
        if non_geom_cols:
            dummy_key = pd.Series(0, index=features.index)
            agg_df = features[non_geom_cols].groupby(dummy_key).agg(aggfunc)
            agg_df = agg_df.reset_index(drop=True)
            agg_df[geom_col] = [final_geom]
            result = gpd.GeoDataFrame(agg_df, geometry=geom_col, crs=crs)
        else:
            result = gpd.GeoDataFrame({geom_col: [final_geom]}, geometry=geom_col, crs=crs)
    else:
        by_list = [by] if isinstance(by, str) else list(by)
        missing_cols = [c for c in by_list if c not in features.columns]
        if missing_cols:
            raise KeyError(
                f"Dissolve column(s) {missing_cols} not found in GeoDataFrame."
            )

        # Pre-group cleanly (handles arbitrary indices and NaN keys, and sends
        # each feature to exactly one worker instead of copying the whole table).
        groups = [group_df for _, group_df in features.groupby(by_list, dropna=False, sort=False)]
        if not groups:
            return empty_geodataframe_like(features)

        worker = _DissolveGroupChunkWorker(by=by_list, aggfunc=aggfunc)
        partial_results = processor.process_features(
            features=groups,
            operation=worker,
            progress_callback=progress_callback,
        )
        valid = [r for r in partial_results if r is not None and len(r) > 0]
        if not valid:
            return empty_geodataframe_like(features)

        result = pd.concat(valid, ignore_index=True)
        if not isinstance(result, gpd.GeoDataFrame):
            result = gpd.GeoDataFrame(result, geometry=geom_col, crs=crs)
        else:
            if result.geometry.name != geom_col and geom_col in result.columns:
                result = result.set_geometry(geom_col)
            if result.crs is None and crs is not None:
                result = result.set_crs(crs)

        if as_index:
            result = result.set_index(by_list)

    if split_multipart and len(result) > 0:
        result = result.explode(index_parts=False).reset_index(drop=not as_index)

    return result


def _dissolve_geometries(
    geometries: Any,
    config: ParallelConfig | None = None,
    split_multipart: bool = False,
    progress_callback: ProgressCallback | None = None,
) -> list[Any]:
    geoms = list(geometries)
    if not geoms:
        return []

    processor = PairwiseProcessor(config)
    partial_unions = processor.process_features(
        features=geoms,
        operation=_DissolveGeometryBatchWorker(),
        progress_callback=progress_callback,
    )
    merged = union_geometries(partial_unions)
    if merged.is_empty:
        return []
    if split_multipart and hasattr(merged, "geoms"):
        return list(merged.geoms)
    return [merged]
