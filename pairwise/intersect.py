"""
Pairwise intersect implementation.

Provides ``pairwise_intersect``, inspired by ESRI's Pairwise Intersect tool,
computing geometric intersections between feature pairs using ``STRtree``
spatial indexing and parallel processing.
"""

from __future__ import annotations

import warnings
from typing import Any, Literal

from .config import ParallelConfig
from .core import PairwiseProcessor, ProgressCallback
from .utils import (
    detect_input_type,
    empty_geodataframe_like,
    extract_geometries,
    filter_geometry_by_type,
    geom_dimension_group,
    get_geometry_column,
    merge_geodataframe_results,
    merge_list_results,
    validate_crs_match,
)

ErrorPolicy = Literal["raise", "warn", "ignore"]


class _IntersectGdfBatchWorker:
    """Picklable worker for GeoDataFrame pairwise intersections using STRtree."""

    def __init__(
        self,
        geom_col1: str,
        geom_col2: str,
        is_self: bool,
        suffixes: tuple[str, str],
        keep_geom_type: bool | str | None,
        on_error: ErrorPolicy,
    ) -> None:
        self.geom_col1 = geom_col1
        self.geom_col2 = geom_col2
        self.is_self = is_self
        self.suffixes = suffixes
        self.keep_geom_type = keep_geom_type
        self.on_error = on_error

    def __call__(self, batch_with_offset: tuple[int, Any], features2: Any) -> Any:
        import geopandas as gpd
        from shapely.strtree import STRtree

        offset, batch = batch_with_offset
        if len(batch) == 0 or len(features2) == 0:
            return None

        geoms2 = list(features2[self.geom_col2])
        tree = STRtree(geoms2)

        cols1 = [c for c in batch.columns if c != self.geom_col1]
        cols2 = [c for c in features2.columns if c != self.geom_col2]
        suf1, suf2 = self.suffixes

        # Pre-extract column arrays for fast indexing instead of iterrows()
        vals1 = {c: batch[c].tolist() for c in cols1}
        vals2 = {c: features2[c].tolist() for c in cols2}
        geoms1 = list(batch[self.geom_col1])

        records: list[dict[str, Any]] = []
        for local_i, geom1 in enumerate(geoms1):
            if geom1 is None or geom1.is_empty:
                continue
            global_i = offset + local_i
            candidates = tree.query(geom1, predicate="intersects")
            for cand in candidates:
                j = int(cand)
                # For self-intersection, strictly take upper triangle (i < j)
                # to skip self-pairs and avoid duplicate (A, B) / (B, A) pairs.
                if self.is_self and j <= global_i:
                    continue

                geom2 = geoms2[j]
                if geom2 is None or geom2.is_empty:
                    continue

                try:
                    inter = geom1.intersection(geom2)
                except Exception as exc:
                    if self.on_error == "raise":
                        raise
                    if self.on_error == "warn":
                        warnings.warn(
                            f"Skipping pair ({global_i}, {j}) during pairwise_intersect: {exc}",
                            UserWarning,
                            stacklevel=2,
                        )
                    continue

                if inter is None or inter.is_empty:
                    continue

                if self.keep_geom_type:
                    if isinstance(self.keep_geom_type, str):
                        target_group: str | None = self.keep_geom_type
                    else:
                        g1 = geom_dimension_group(geom1)
                        g2 = geom_dimension_group(geom2)
                        # Minimum dimension of the two input geometries
                        order = {"point": 0, "line": 1, "polygon": 2}
                        if g1 is not None and g2 is not None:
                            target_group = g1 if order[g1] <= order[g2] else g2
                        else:
                            target_group = g1 or g2
                    inter = filter_geometry_by_type(inter, target_group)
                    if inter is None or inter.is_empty:
                        continue

                rec: dict[str, Any] = {}
                for c in cols1:
                    rec[f"{c}{suf1}"] = vals1[c][local_i]
                for c in cols2:
                    rec[f"{c}{suf2}"] = vals2[c][j]
                rec[self.geom_col1] = inter
                records.append(rec)

        if not records:
            return None
        return gpd.GeoDataFrame(records, geometry=self.geom_col1, crs=batch.crs)


class _IntersectGeomBatchWorker:
    """Picklable worker for geometry-list pairwise intersections using STRtree."""

    def __init__(
        self,
        is_self: bool,
        keep_geom_type: bool | str | None,
        on_error: ErrorPolicy,
    ) -> None:
        self.is_self = is_self
        self.keep_geom_type = keep_geom_type
        self.on_error = on_error

    def __call__(
        self, batch_with_offset: tuple[int, list[Any]], geoms2: list[Any]
    ) -> list[Any]:
        from shapely.strtree import STRtree

        offset, batch = batch_with_offset
        if not batch or not geoms2:
            return []

        tree = STRtree(geoms2)
        results: list[Any] = []

        for local_i, geom1 in enumerate(batch):
            if geom1 is None or geom1.is_empty:
                continue
            global_i = offset + local_i
            candidates = tree.query(geom1, predicate="intersects")
            for cand in candidates:
                j = int(cand)
                if self.is_self and j <= global_i:
                    continue
                geom2 = geoms2[j]
                if geom2 is None or geom2.is_empty:
                    continue
                try:
                    inter = geom1.intersection(geom2)
                except Exception as exc:
                    if self.on_error == "raise":
                        raise
                    if self.on_error == "warn":
                        warnings.warn(
                            f"Skipping pair ({global_i}, {j}) during pairwise_intersect: {exc}",
                            UserWarning,
                            stacklevel=2,
                        )
                    continue

                if inter is None or inter.is_empty:
                    continue

                if self.keep_geom_type:
                    if isinstance(self.keep_geom_type, str):
                        target_group: str | None = self.keep_geom_type
                    else:
                        g1 = geom_dimension_group(geom1)
                        g2 = geom_dimension_group(geom2)
                        order = {"point": 0, "line": 1, "polygon": 2}
                        if g1 is not None and g2 is not None:
                            target_group = g1 if order[g1] <= order[g2] else g2
                        else:
                            target_group = g1 or g2
                    inter = filter_geometry_by_type(inter, target_group)
                    if inter is None or inter.is_empty:
                        continue

                results.append(inter)

        return results


def _make_offset_batches(
    features: Any, processor: PairwiseProcessor
) -> list[tuple[int, Any]]:
    """Create balanced batches paired with their global starting integer offset."""
    raw_batches = processor._create_balanced_batches(
        features, processor.config.num_processes
    )
    offset_batches: list[tuple[int, Any]] = []
    offset = 0
    for b in raw_batches:
        offset_batches.append((offset, b))
        offset += len(b)
    return offset_batches


class _SingleItemBatchAdapter:
    """Adapter that unwraps a 1-item batch list produced by batch_size=1."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    def __call__(self, batch_list: list[tuple[int, Any]], features2: Any) -> Any:
        # batch_list has length 1 when batch_size=1, or >1 if combined
        outputs = [self.inner(item, features2) for item in batch_list]
        if len(outputs) == 1:
            return outputs[0]
        return outputs


def pairwise_intersect(
    input_features: Any,
    intersect_features: Any | None = None,
    config: ParallelConfig | None = None,
    keep_geom_type: bool | str | None = False,
    suffixes: tuple[str, str] = ("_1", "_2"),
    on_error: ErrorPolicy = "raise",
    progress_callback: ProgressCallback | None = None,
) -> Any:
    """
    Compute geometric intersections between feature pairs using ``STRtree``
    spatial indexing and parallel processing.

    Parameters
    ----------
    input_features : GeoDataFrame or Sequence[BaseGeometry]
        First set of features.
    intersect_features : GeoDataFrame or Sequence[BaseGeometry], optional
        Second set of features. If None, performs self-intersection of
        ``input_features`` (emitting each unordered overlapping pair once).
    config : ParallelConfig, optional
        Parallel processing configuration.
    keep_geom_type : bool or {'point', 'line', 'polygon'}, default False
        If True, filter intersections to the minimum dimension of the input
        pair (e.g., polygon-polygon intersection drops boundary lines/points).
        Can also be an explicit type group string.
    suffixes : tuple of (str, str), default ('_1', '_2')
        Column name suffixes for attributes from the first and second GeoDataFrames.
    on_error : {'raise', 'warn', 'ignore'}, default 'raise'
        How to handle geometry/topology exceptions during intersection.
    progress_callback : Callable[[int, int], None], optional
        Optional callback ``(completed_batches, total_batches)``.

    Returns
    -------
    GeoDataFrame or list
        Intersection features matching the input container type.
    """
    processor = PairwiseProcessor(config)
    input_type = detect_input_type(input_features)
    is_self = intersect_features is None or (intersect_features is input_features)

    if intersect_features is None:
        intersect_features = input_features

    if input_type == "geopandas":
        import geopandas as gpd

        geom_col1 = get_geometry_column(input_features)
        if not isinstance(intersect_features, gpd.GeoDataFrame):
            # Allow intersecting a GeoDataFrame with a geometry / list of geometries
            geoms2 = extract_geometries(intersect_features)
            intersect_gdf = gpd.GeoDataFrame(
                geometry=geoms2, crs=input_features.crs
            )
            geom_col2 = "geometry"
        else:
            validate_crs_match(
                input_features, intersect_features, "pairwise_intersect"
            )
            intersect_gdf = intersect_features
            geom_col2 = get_geometry_column(intersect_gdf)

        suf1, suf2 = suffixes
        out_cols = (
            [f"{c}{suf1}" for c in input_features.columns if c != geom_col1]
            + [f"{c}{suf2}" for c in intersect_gdf.columns if c != geom_col2]
            + [geom_col1]
        )
        template = empty_geodataframe_like(
            input_features, columns=out_cols, geometry_column=geom_col1
        )

        if len(input_features) == 0 or len(intersect_gdf) == 0:
            return template

        offset_batches = _make_offset_batches(input_features, processor)
        worker = _SingleItemBatchAdapter(
            _IntersectGdfBatchWorker(
                geom_col1=geom_col1,
                geom_col2=geom_col2,
                is_self=is_self,
                suffixes=suffixes,
                keep_geom_type=keep_geom_type,
                on_error=on_error,
            )
        )

        # Ensure min_features check is evaluated against original feature count
        effective_config = ParallelConfig(
            factor=processor.config.factor,
            backend=processor.config.backend,
            min_features=0
            if len(input_features) >= processor.config.min_features
            else len(offset_batches) + 1,
        )
        batch_processor = PairwiseProcessor(effective_config)
        results = batch_processor.process_pairwise(
            features1=offset_batches,
            features2=intersect_gdf,
            operation=worker,
            batch_size=1,
            progress_callback=progress_callback,
        )
        return merge_geodataframe_results(results, template=template)

    # Sequence / Shapely list
    geoms1 = list(input_features)
    geoms2 = extract_geometries(intersect_features) if not is_self else geoms1
    if not geoms1 or not geoms2:
        return []

    offset_batches = _make_offset_batches(geoms1, processor)
    geom_worker = _SingleItemBatchAdapter(
        _IntersectGeomBatchWorker(
            is_self=is_self,
            keep_geom_type=keep_geom_type,
            on_error=on_error,
        )
    )
    effective_config = ParallelConfig(
        factor=processor.config.factor,
        backend=processor.config.backend,
        min_features=0
        if len(geoms1) >= processor.config.min_features
        else len(offset_batches) + 1,
    )
    batch_processor = PairwiseProcessor(effective_config)
    results = batch_processor.process_pairwise(
        features1=offset_batches,
        features2=geoms2,
        operation=geom_worker,
        batch_size=1,
        progress_callback=progress_callback,
    )
    return merge_list_results(results)
