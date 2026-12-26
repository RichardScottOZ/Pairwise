"""
Pairwise erase implementation.

Provides ``pairwise_erase``, inspired by ESRI's Pairwise Erase tool,
removing portions of input features that overlap erase features using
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
    union_geometries,
    validate_crs_match,
)

ErrorPolicy = Literal["raise", "warn", "ignore"]


class _EraseBatchWorker:
    """
    Picklable batch worker for erase operations using STRtree spatial indexing
    to pass non-overlapping features straight through and difference only
    against intersecting erase geometries.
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

    def __call__(self, batch: Any, erase_geoms: list[Any]) -> Any:
        if not erase_geoms:
            return batch.copy() if self.input_type == "geopandas" else list(batch)

        if self.input_type == "geopandas":
            return self._erase_geodataframe(batch, erase_geoms)
        return self._erase_sequence(batch, erase_geoms)

    @staticmethod
    def _build_index(erase_geoms: list[Any]) -> tuple[Any, Any]:
        import shapely

        if len(erase_geoms) == 1:
            single = erase_geoms[0]
            if hasattr(shapely, "prepare"):
                shapely.prepare(single)
            return None, single
        from shapely.strtree import STRtree

        return STRtree(erase_geoms), None

    def _erase_single(
        self,
        geom: Any,
        erase_geoms: list[Any],
        tree: Any,
        single_erase: Any,
    ) -> Any:
        if geom is None or geom.is_empty:
            return None

        try:
            if single_erase is not None:
                if not single_erase.intersects(geom):
                    return geom
                erased = geom.difference(single_erase)
            else:
                candidate_indices = tree.query(geom, predicate="intersects")
                if len(candidate_indices) == 0:
                    return geom
                if len(candidate_indices) == 1:
                    target = erase_geoms[int(candidate_indices[0])]
                else:
                    target = union_geometries(
                        [erase_geoms[int(i)] for i in candidate_indices]
                    )
                erased = geom.difference(target)
        except Exception as exc:
            if self.on_error == "raise":
                raise
            if self.on_error == "warn":
                warnings.warn(
                    f"Skipping geometry during pairwise_erase due to error: {exc}",
                    UserWarning,
                    stacklevel=2,
                )
            return None

        if erased is None or erased.is_empty:
            return None

        if self.keep_geom_type:
            target_group = (
                self.keep_geom_type
                if isinstance(self.keep_geom_type, str)
                else geom_dimension_group(geom)
            )
            erased = filter_geometry_by_type(erased, target_group)

        return erased

    def _erase_geodataframe(self, batch: Any, erase_geoms: list[Any]) -> Any:
        tree, single_erase = self._build_index(erase_geoms)
        keep_mask: list[bool] = []
        new_geoms: list[Any] = []

        for geom in batch[self.geom_col]:
            erased = self._erase_single(geom, erase_geoms, tree, single_erase)
            if erased is not None and not erased.is_empty:
                keep_mask.append(True)
                new_geoms.append(erased)
            else:
                keep_mask.append(False)

        if not new_geoms:
            return empty_geodataframe_like(batch)

        out = batch.loc[keep_mask].copy()
        out[self.geom_col] = new_geoms
        return out

    def _erase_sequence(self, batch: Any, erase_geoms: list[Any]) -> list[Any]:
        if self.input_type == "generic":
            erase_target = (
                erase_geoms[0]
                if len(erase_geoms) == 1
                else union_geometries(erase_geoms)
            )
            erased_items: list[Any] = []
            for item in batch:
                try:
                    res = item.difference(erase_target)
                except AttributeError as exc:
                    raise ValueError(
                        "Cannot erase features: items must support .difference() "
                        "or be a GeoDataFrame."
                    ) from exc
                if not getattr(res, "is_empty", False):
                    erased_items.append(res)
            return erased_items

        tree, single_erase = self._build_index(erase_geoms)
        results: list[Any] = []
        for geom in batch:
            erased = self._erase_single(geom, erase_geoms, tree, single_erase)
            if erased is not None and not erased.is_empty:
                results.append(erased)
        return results


def pairwise_erase(
    input_features: Any,
    erase_features: Any,
    config: ParallelConfig | None = None,
    keep_geom_type: bool | str | None = False,
    on_error: ErrorPolicy = "raise",
    progress_callback: ProgressCallback | None = None,
) -> Any:
    """
    Remove portions of input features overlapping erase features using parallel processing.

    Uses ``STRtree`` spatial indexing so features disjoint from all erase
    geometries are preserved without geometry difference calls.

    Parameters
    ----------
    input_features : GeoDataFrame or Sequence[BaseGeometry]
        Input features to erase from.
    erase_features : GeoDataFrame, GeoSeries, BaseGeometry, or Sequence[BaseGeometry]
        Features defining areas to erase.
    config : ParallelConfig, optional
        Parallel processing configuration.
    keep_geom_type : bool or {'point', 'line', 'polygon'}, default False
        If True, retain only output geometry components matching each input
        feature's original dimension. Can also be an explicit type group string.
    on_error : {'raise', 'warn', 'ignore'}, default 'raise'
        How to handle geometry/topology exceptions during erasing.
    progress_callback : Callable[[int, int], None], optional
        Optional callback ``(completed_batches, total_batches)``.

    Returns
    -------
    GeoDataFrame or list
        Erased features matching the input container type.
    """
    processor = PairwiseProcessor(config)
    input_type = detect_input_type(input_features)

    if input_type == "geopandas":
        validate_crs_match(input_features, erase_features, "pairwise_erase")
        geom_col = get_geometry_column(input_features)
        if len(input_features) == 0:
            return empty_geodataframe_like(input_features)
    else:
        geom_col = "geometry"

    erase_geoms = extract_geometries(erase_features)
    if not erase_geoms:
        if input_type == "geopandas":
            return input_features.copy()
        return list(input_features)

    worker = _EraseBatchWorker(
        input_type=input_type,
        geom_col=geom_col,
        keep_geom_type=keep_geom_type,
        on_error=on_error,
    )

    results = processor.process_pairwise(
        features1=input_features,
        features2=erase_geoms,
        operation=worker,
        progress_callback=progress_callback,
    )

    if input_type == "geopandas":
        return merge_geodataframe_results(results, template=input_features)
    return merge_list_results(results)


def _get_erase_geometry(erase_features: Any) -> Any:
    """Backward-compatible helper returning a unified erase geometry."""
    geoms = extract_geometries(erase_features)
    if len(geoms) == 1:
        return geoms[0]
    return union_geometries(geoms)
