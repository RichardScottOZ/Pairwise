"""
Pairwise buffer implementation.

Provides ``pairwise_buffer``, inspired by ESRI's Pairwise Buffer tool,
creating buffer polygons around features using parallel processing.
"""

from __future__ import annotations

from collections.abc import Iterable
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


class _BufferBatchWorker:
    """Picklable batch worker for buffer operations."""

    def __init__(
        self,
        input_type: str,
        distance: Any,
        geom_col: str,
        buffer_kwargs: dict[str, Any],
    ) -> None:
        self.input_type = input_type
        self.distance = distance
        self.geom_col = geom_col
        self.buffer_kwargs = buffer_kwargs

    def __call__(self, batch: Any) -> Any:
        if self.input_type == "geopandas":
            return self._buffer_geodataframe(batch)
        return self._buffer_sequence(batch)

    def _buffer_geodataframe(self, batch: Any) -> Any:
        batch_copy = batch.copy()
        if isinstance(self.distance, str):
            dist_values = batch_copy[self.distance]
        elif isinstance(batch_copy, tuple):
            # Defensive fallback (not expected for GeoDataFrame)
            dist_values = self.distance
        else:
            dist_values = self.distance
        batch_copy[self.geom_col] = batch_copy[self.geom_col].buffer(
            dist_values, **self.buffer_kwargs
        )
        return batch_copy

    def _buffer_sequence(self, batch: Any) -> list[Any]:
        # When per-feature distances are provided as a sequence, batch contains
        # (geometry, distance) pairs.
        if self.distance is None:
            pairs = batch
            try:
                return [
                    geom.buffer(dist, **self.buffer_kwargs)
                    for geom, dist in pairs
                ]
            except AttributeError as exc:
                raise ValueError(
                    "Cannot buffer features: items must support .buffer()."
                ) from exc

        try:
            return [
                geom.buffer(self.distance, **self.buffer_kwargs)
                for geom in batch
            ]
        except AttributeError as exc:
            raise ValueError(
                "Cannot buffer features: items must support .buffer() "
                "or be a GeoDataFrame."
            ) from exc


class _BufferGeoDataFrameWithArrayWorker:
    """Picklable batch worker when a GeoDataFrame uses a positional distance sequence."""

    def __init__(self, geom_col: str, buffer_kwargs: dict[str, Any]) -> None:
        self.geom_col = geom_col
        self.buffer_kwargs = buffer_kwargs

    def __call__(self, batch_pairs: Any) -> Any:
        import pandas as pd

        parts = []
        for batch, dists in batch_pairs:
            batch_copy = batch.copy()
            batch_copy[self.geom_col] = batch_copy[self.geom_col].buffer(
                dists, **self.buffer_kwargs
            )
            parts.append(batch_copy)
        if len(parts) == 1:
            return parts[0]
        return pd.concat(parts, ignore_index=True)


def pairwise_buffer(
    features: Any,
    distance: float | int | str | Iterable[float | int],
    config: ParallelConfig | None = None,
    dissolve: bool = False,
    dissolve_by: str | list[str] | None = None,
    aggfunc: Any = "first",
    single_sided: bool = False,
    progress_callback: ProgressCallback | None = None,
    **kwargs: Any,
) -> Any:
    """
    Create buffer polygons around features using parallel processing.

    Mimics ESRI's Pairwise Buffer tool by dividing input features into
    balanced batches and buffering them in parallel across workers.

    Parameters
    ----------
    features : GeoDataFrame or Sequence[BaseGeometry]
        Input features to buffer.
    distance : float, int, str, or Sequence[float]
        Buffer distance in the coordinate system's units:
        - Scalar ``float`` or ``int``: uniform buffer distance.
        - ``str``: column name in a GeoDataFrame containing per-feature distances.
        - Sequence/Series/array: per-feature distances matching ``len(features)``.
    config : ParallelConfig, optional
        Parallel processing configuration. If None, uses default config.
    dissolve : bool, default False
        Whether to dissolve overlapping buffers into unified features.
        Supported for both GeoDataFrames and geometry lists.
    dissolve_by : str or list of str, optional
        Column name(s) to dissolve by (GeoDataFrame only). Implies ``dissolve=True``.
    aggfunc : str or dict, default 'first'
        Aggregation function used when ``dissolve=True`` on a GeoDataFrame.
    single_sided : bool, default False
        If True, create a single-sided buffer (left for positive distance,
        right for negative distance).
    progress_callback : Callable[[int, int], None], optional
        Optional callback ``(completed_batches, total_batches)``.
    **kwargs : dict
        Additional keyword arguments forwarded to Shapely/GeoPandas ``buffer()``
        (e.g., ``quad_segs``, ``resolution``, ``cap_style``, ``join_style``,
        ``mitre_limit``).

    Returns
    -------
    GeoDataFrame or list
        Buffered features matching the input container type.
    """
    if isinstance(distance, bool):
        raise ValueError(f"Invalid buffer distance: boolean {distance!r} is not allowed.")

    processor = PairwiseProcessor(config)
    input_type = detect_input_type(features)

    buffer_kwargs = dict(kwargs)
    if single_sided:
        buffer_kwargs["single_sided"] = True

    if dissolve_by is not None:
        dissolve = True

    if input_type == "geopandas":
        warn_if_geographic_crs(features, "pairwise_buffer")
        geom_col = get_geometry_column(features)

        if len(features) == 0:
            return empty_geodataframe_like(features)

        if isinstance(distance, str):
            if distance not in features.columns:
                raise KeyError(
                    f"Distance column {distance!r} not found in GeoDataFrame."
                )
            worker: Any = _BufferBatchWorker(
                input_type="geopandas",
                distance=distance,
                geom_col=geom_col,
                buffer_kwargs=buffer_kwargs,
            )
            results = processor.process_features(
                features=features,
                operation=worker,
                progress_callback=progress_callback,
            )
        elif isinstance(distance, (int, float)):
            worker = _BufferBatchWorker(
                input_type="geopandas",
                distance=distance,
                geom_col=geom_col,
                buffer_kwargs=buffer_kwargs,
            )
            results = processor.process_features(
                features=features,
                operation=worker,
                progress_callback=progress_callback,
            )
        else:
            dist_list = list(distance)
            if len(dist_list) != len(features):
                raise ValueError(
                    f"Length of distance sequence ({len(dist_list)}) must match "
                    f"number of features ({len(features)})."
                )
            n_batches = max(1, min(processor.config.num_processes, len(features)))
            feat_batches = processor._create_balanced_batches(features, n_batches)
            dist_batches = processor._create_balanced_batches(dist_list, n_batches)
            paired = list(zip(feat_batches, dist_batches, strict=True))
            array_worker = _BufferGeoDataFrameWithArrayWorker(
                geom_col=geom_col, buffer_kwargs=buffer_kwargs
            )
            effective_config = ParallelConfig(
                factor=processor.config.factor,
                backend=processor.config.backend,
                min_features=0
                if len(features) >= processor.config.min_features
                else len(paired) + 1,
            )
            batch_processor = PairwiseProcessor(effective_config)
            results = batch_processor.process_features(
                features=paired,
                operation=array_worker,
                batch_size=1,
                progress_callback=progress_callback,
            )

        return merge_geodataframe_results(
            results,
            dissolve=dissolve,
            dissolve_by=dissolve_by,
            aggfunc=aggfunc,
            template=features,
        )

    # Sequence / Shapely list / generic
    if isinstance(distance, str):
        raise ValueError(
            "Column-name distance is only supported for GeoDataFrame inputs."
        )

    features_list = list(features)
    if len(features_list) == 0:
        return []

    if isinstance(distance, (int, float)):
        worker = _BufferBatchWorker(
            input_type=input_type,
            distance=distance,
            geom_col="geometry",
            buffer_kwargs=buffer_kwargs,
        )
        results = processor.process_features(
            features=features_list,
            operation=worker,
            progress_callback=progress_callback,
        )
    else:
        dist_list = list(distance)
        if len(dist_list) != len(features_list):
            raise ValueError(
                f"Length of distance sequence ({len(dist_list)}) must match "
                f"number of features ({len(features_list)})."
            )
        worker = _BufferBatchWorker(
            input_type=input_type,
            distance=None,
            geom_col="geometry",
            buffer_kwargs=buffer_kwargs,
        )
        results = processor.process_features(
            features=list(zip(features_list, dist_list, strict=True)),
            operation=worker,
            progress_callback=progress_callback,
        )

    return merge_list_results(results, dissolve=dissolve)
