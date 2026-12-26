"""
Pairwise clip implementation.

Provides ``pairwise_clip``, inspired by ESRI's Pairwise Clip tool,
extracting input features within clip boundaries using spatial indexing
and parallel processing.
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
    union_geometries,
    validate_crs_match,
)

ErrorPolicy = Literal["raise", "warn", "ignore"]


class _ClipBatchWorker:
    """
    Picklable batch worker for clip operations using STRtree spatial indexing
    and prepared geometries.
    """

    def __init__(
        self,
        input_type: str,
        geom_col: str,
        keep_geom_type: bool | str | None,
        on_error: ErrorPolicy,
    ) -> None:
        self.input_type = input_type
        self.geom_col = geom_col
        self.keep_geom_type = keep_geom_type
        self.on_error = on_error

    def __call__(self, batch: Any, clip_geoms: list[Any]) -> Any:
        if not clip_geoms:
            if self.input_type == "geopandas":
                return empty_geodataframe_like(batch)
            return []

        if self.input_type == "geopandas":
            return self._clip_geodataframe(batch, clip_geoms)
        return self._clip_sequence(batch, clip_geoms)

    def _clip_single(
        self,
        geom: Any,
        clip_geoms: list[Any],
        tree: Any,
        single_clip: Any,
    ) -> Any:
        if geom is None or geom.is_empty:
            return None

        try:
            if single_clip is not None:
                if not single_clip.intersects(geom):
                    return None
                clipped = geom.intersection(single_clip)
            else:
                candidate_indices = tree.query(geom, predicate="intersects")
                if len(candidate_indices) == 0:
                    return None
                if len(candidate_indices) == 1:
                    target = clip_geoms[int(candidate_indices[0])]
                else:
                    target = union_geometries(
                        [clip_geoms[int(i)] for i in candidate_indices]
                    )
                clipped = geom.intersection(target)
        except Exception as exc:
            if self.on_error == "raise":
                raise
            if self.on_error == "warn":
                warnings.warn(
                    f"Skipping geometry during pairwise_clip due to error: {exc}",
                    UserWarning,
                    stacklevel=2,
                )
            return None

        if clipped is None or clipped.is_empty:
            return None

        if self.keep_geom_type:
            target_group = (
                self.keep_geom_type
                if isinstance(self.keep_geom_type, str)
                else geom_dimension_group(geom)
            )
            clipped = filter_geometry_by_type(clipped, target_group)

        return clipped

    @staticmethod
    def _build_index(clip_geoms: list[Any]) -> tuple[Any, Any]:
        import shapely

        if len(clip_geoms) == 1:
            single = clip_geoms[0]
            if hasattr(shapely, "prepare"):
                shapely.prepare(single)
            return None, single
        from shapely.strtree import STRtree

        return STRtree(clip_geoms), None

    def _clip_geodataframe(self, batch: Any, clip_geoms: list[Any]) -> Any:
        tree, single_clip = self._build_index(clip_geoms)
        keep_mask: list[bool] = []
        new_geoms: list[Any] = []

        for geom in batch[self.geom_col]:
            clipped = self._clip_single(geom, clip_geoms, tree, single_clip)
            if clipped is not None and not clipped.is_empty:
                keep_mask.append(True)
                new_geoms.append(clipped)
            else:
                keep_mask.append(False)

        if not new_geoms:
            return empty_geodataframe_like(batch)

        out = batch.loc[keep_mask].copy()
        out[self.geom_col] = new_geoms
        return out

    def _clip_sequence(self, batch: Any, clip_geoms: list[Any]) -> list[Any]:
        if self.input_type == "generic":
            # Generic objects with .intersection()
            clip_target = (
                clip_geoms[0]
                if len(clip_geoms) == 1
                else union_geometries(clip_geoms)
            )
            clipped_items: list[Any] = []
            for item in batch:
                try:
                    res = item.intersection(clip_target)
                except AttributeError as exc:
                    raise ValueError(
                        "Cannot clip features: items must support .intersection() "
                        "or be a GeoDataFrame."
                    ) from exc
                if not getattr(res, "is_empty", False):
                    clipped_items.append(res)
            return clipped_items

        tree, single_clip = self._build_index(clip_geoms)
        results: list[Any] = []
        for geom in batch:
            clipped = self._clip_single(geom, clip_geoms, tree, single_clip)
            if clipped is not None and not clipped.is_empty:
                results.append(clipped)
        return results


def pairwise_clip(
    input_features: Any,
    clip_features: Any,
    config: ParallelConfig | None = None,
    keep_geom_type: bool | str | None = False,
    on_error: ErrorPolicy = "raise",
    progress_callback: ProgressCallback | None = None,
) -> Any:
    """
    Extract input features that fall within clip features using parallel processing.

    Uses ``STRtree`` spatial indexing (or prepared geometries for a single clip
    boundary) to skip non-overlapping features and clip only against intersecting
    clip polygons.

    Parameters
    ----------
    input_features : GeoDataFrame or Sequence[BaseGeometry]
        Input features to clip.
    clip_features : GeoDataFrame, GeoSeries, BaseGeometry, or Sequence[BaseGeometry]
        Features defining the clip boundary.
    config : ParallelConfig, optional
        Parallel processing configuration.
    keep_geom_type : bool or {'point', 'line', 'polygon'}, default False
        If True, retain only output geometry components matching each input
        feature's original dimension (dropping boundary line/point slivers from
        polygon clips). Can also be an explicit type group string.
    on_error : {'raise', 'warn', 'ignore'}, default 'raise'
        How to handle geometry/topology exceptions during clipping.
    progress_callback : Callable[[int, int], None], optional
        Optional callback ``(completed_batches, total_batches)``.

    Returns
    -------
    GeoDataFrame or list
        Clipped features matching the input container type.
    """
    processor = PairwiseProcessor(config)
    input_type = detect_input_type(input_features)

    if input_type == "geopandas":
        validate_crs_match(input_features, clip_features, "pairwise_clip")
        geom_col = get_geometry_column(input_features)
        if len(input_features) == 0:
            return empty_geodataframe_like(input_features)
    else:
        geom_col = "geometry"

    clip_geoms = extract_geometries(clip_features)
    if not clip_geoms:
        if input_type == "geopandas":
            return empty_geodataframe_like(input_features)
        return []

    worker = _ClipBatchWorker(
        input_type=input_type,
        geom_col=geom_col,
        keep_geom_type=keep_geom_type,
        on_error=on_error,
    )

    results = processor.process_pairwise(
        features1=input_features,
        features2=clip_geoms,
        operation=worker,
        progress_callback=progress_callback,
    )

    if input_type == "geopandas":
        return merge_geodataframe_results(results, template=input_features)
    return merge_list_results(results)


def _get_clip_geometry(clip_features: Any) -> Any:
    """Backward-compatible helper returning a unified clip geometry."""
    geoms = extract_geometries(clip_features)
    if len(geoms) == 1:
        return geoms[0]
    return union_geometries(geoms)
