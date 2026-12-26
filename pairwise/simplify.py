"""
Pairwise simplify implementation.

Provides ``pairwise_simplify``, simplifying feature geometries in parallel
batches using Douglas-Peucker simplification with optional topology preservation.
"""

from __future__ import annotations

from typing import Any

from .config import ParallelConfig
from .core import PairwiseProcessor, ProgressCallback
from .utils import (
    detect_input_type,
    empty_geodataframe_like,
    get_geometry_column,
    merge_geodataframe_results,
    merge_list_results,
    warn_if_geographic_crs,
)


class _SimplifyBatchWorker:
    """Picklable batch worker for geometry simplification."""

    def __init__(
        self,
        input_type: str,
        tolerance: float,
        preserve_topology: bool,
        geom_col: str,
    ) -> None:
        self.input_type = input_type
        self.tolerance = tolerance
        self.preserve_topology = preserve_topology
        self.geom_col = geom_col

    def __call__(self, batch: Any) -> Any:
        if self.input_type == "geopandas":
            batch_copy = batch.copy()
            batch_copy[self.geom_col] = batch_copy[self.geom_col].simplify(
                self.tolerance, preserve_topology=self.preserve_topology
            )
            return batch_copy

        try:
            return [
                geom.simplify(
                    self.tolerance, preserve_topology=self.preserve_topology
                )
                for geom in batch
            ]
        except AttributeError as exc:
            raise ValueError(
                "Cannot simplify features: items must support .simplify() "
                "or be a GeoDataFrame."
            ) from exc


def pairwise_simplify(
    features: Any,
    tolerance: float,
    preserve_topology: bool = True,
    config: ParallelConfig | None = None,
    progress_callback: ProgressCallback | None = None,
) -> Any:
    """
    Simplify feature geometries using parallel processing.

    Parameters
    ----------
    features : GeoDataFrame or Sequence[BaseGeometry]
        Input features to simplify.
    tolerance : float
        Simplification distance tolerance (must be >= 0).
    preserve_topology : bool, default True
        If True, use topology-preserving simplification to avoid creating
        invalid geometries or self-intersections.
    config : ParallelConfig, optional
        Parallel processing configuration.
    progress_callback : Callable[[int, int], None], optional
        Optional callback ``(completed_batches, total_batches)``.

    Returns
    -------
    GeoDataFrame or list
        Simplified features matching the input container type.
    """
    if tolerance < 0:
        raise ValueError(f"tolerance must be >= 0, got {tolerance}")

    processor = PairwiseProcessor(config)
    input_type = detect_input_type(features)

    if input_type == "geopandas":
        warn_if_geographic_crs(features, "pairwise_simplify")
        geom_col = get_geometry_column(features)
        if len(features) == 0:
            return empty_geodataframe_like(features)
        worker = _SimplifyBatchWorker(
            input_type="geopandas",
            tolerance=tolerance,
            preserve_topology=preserve_topology,
            geom_col=geom_col,
        )
        results = processor.process_features(
            features=features,
            operation=worker,
            progress_callback=progress_callback,
        )
        return merge_geodataframe_results(results, template=features)

    features_list: list[Any] = list(features)
    if not features_list:
        return []

    worker = _SimplifyBatchWorker(
        input_type=input_type,
        tolerance=tolerance,
        preserve_topology=preserve_topology,
        geom_col="geometry",
    )
    results = processor.process_features(
        features=features_list,
        operation=worker,
        progress_callback=progress_callback,
    )
    return merge_list_results(results)
