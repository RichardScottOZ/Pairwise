"""
Pairwise spatial join implementation.

Provides ``pairwise_spatial_join``, joining attributes between two GeoDataFrames
based on spatial predicates using ``STRtree`` spatial indexing and parallel batches.
"""

from __future__ import annotations

from typing import Any, Literal

from .config import ParallelConfig
from .core import PairwiseProcessor, ProgressCallback
from .utils import (
    detect_input_type,
    empty_geodataframe_like,
    get_geometry_column,
    merge_geodataframe_results,
    validate_crs_match,
)

JoinType = Literal["inner", "left"]
_VALID_PREDICATES = (
    "intersects",
    "contains",
    "within",
    "touches",
    "crosses",
    "overlaps",
    "covers",
    "covered_by",
    "dwithin",
)


class _SpatialJoinBatchWorker:
    """Picklable batch worker for parallel STRtree spatial joins."""

    def __init__(
        self,
        geom_col_left: str,
        geom_col_right: str,
        predicate: str,
        how: JoinType,
        distance: float | None,
        suffixes: tuple[str, str],
    ) -> None:
        self.geom_col_left = geom_col_left
        self.geom_col_right = geom_col_right
        self.predicate = predicate
        self.how = how
        self.distance = distance
        self.suffixes = suffixes

    def __call__(self, left_batch: Any, right_gdf: Any) -> Any:
        import geopandas as gpd
        from shapely.strtree import STRtree

        if len(left_batch) == 0:
            return None

        right_geoms = list(right_gdf[self.geom_col_right])
        tree = STRtree(right_geoms) if len(right_geoms) > 0 else None

        left_cols = [c for c in left_batch.columns if c != self.geom_col_left]
        right_cols = [c for c in right_gdf.columns if c != self.geom_col_right]
        overlap_cols = set(left_cols) & set(right_cols)
        lsuf, rsuf = self.suffixes

        left_vals = {c: left_batch[c].tolist() for c in left_cols}
        right_vals = {c: right_gdf[c].tolist() for c in right_cols}
        left_geoms = list(left_batch[self.geom_col_left])

        records: list[dict[str, Any]] = []
        for i, geom in enumerate(left_geoms):
            if tree is not None and geom is not None and not geom.is_empty:
                if self.predicate == "dwithin":
                    matches = tree.query(
                        geom, predicate="dwithin", distance=self.distance
                    )
                else:
                    matches = tree.query(geom, predicate=self.predicate)
            else:
                matches = []

            if len(matches) == 0:
                if self.how == "left":
                    rec = self._build_record(
                        i, None, geom, left_cols, right_cols, overlap_cols,
                        left_vals, right_vals, lsuf, rsuf
                    )
                    records.append(rec)
            else:
                for m in matches:
                    j = int(m)
                    rec = self._build_record(
                        i, j, geom, left_cols, right_cols, overlap_cols,
                        left_vals, right_vals, lsuf, rsuf
                    )
                    records.append(rec)

        if not records:
            return None
        return gpd.GeoDataFrame(
            records, geometry=self.geom_col_left, crs=left_batch.crs
        )

    def _build_record(
        self,
        i: int,
        j: int | None,
        geom: Any,
        left_cols: list[str],
        right_cols: list[str],
        overlap_cols: set[str],
        left_vals: dict[str, list[Any]],
        right_vals: dict[str, list[Any]],
        lsuf: str,
        rsuf: str,
    ) -> dict[str, Any]:
        rec: dict[str, Any] = {}
        for c in left_cols:
            out_name = f"{c}{lsuf}" if c in overlap_cols else c
            rec[out_name] = left_vals[c][i]
        for c in right_cols:
            out_name = f"{c}{rsuf}" if c in overlap_cols else c
            rec[out_name] = right_vals[c][j] if j is not None else None
        rec[self.geom_col_left] = geom
        return rec


def pairwise_spatial_join(
    left_features: Any,
    right_features: Any,
    how: JoinType = "inner",
    predicate: str = "intersects",
    distance: float | None = None,
    suffixes: tuple[str, str] = ("_left", "_right"),
    config: ParallelConfig | None = None,
    progress_callback: ProgressCallback | None = None,
) -> Any:
    """
    Spatially join attributes from ``right_features`` onto ``left_features``
    using ``STRtree`` spatial indexing and parallel processing.

    Parameters
    ----------
    left_features : GeoDataFrame
        Left (target) GeoDataFrame whose geometries are preserved.
    right_features : GeoDataFrame
        Right (join) GeoDataFrame whose attributes are attached on match.
    how : {'inner', 'left'}, default 'inner'
        Join type: ``'inner'`` keeps only matching pairs; ``'left'`` keeps all
        left features with ``None``/``NaN`` for unmatched right columns.
    predicate : str, default 'intersects'
        Spatial predicate supported by Shapely ``STRtree.query``:
        ``'intersects'``, ``'contains'``, ``'within'``, ``'touches'``,
        ``'crosses'``, ``'overlaps'``, ``'covers'``, ``'covered_by'``,
        or ``'dwithin'`` (requires ``distance``).
    distance : float, optional
        Distance threshold when ``predicate='dwithin'``.
    suffixes : tuple of (str, str), default ('_left', '_right')
        Suffixes applied to overlapping non-geometry column names.
    config : ParallelConfig, optional
        Parallel processing configuration.
    progress_callback : Callable[[int, int], None], optional
        Optional callback ``(completed_batches, total_batches)``.

    Returns
    -------
    GeoDataFrame
        Spatially joined GeoDataFrame preserving left CRS and geometry column.
    """
    if detect_input_type(left_features) != "geopandas" or detect_input_type(right_features) != "geopandas":
        raise TypeError(
            "pairwise_spatial_join requires GeoDataFrame inputs for both left and right features."
        )
    if how not in ("inner", "left"):
        raise ValueError(f"Invalid join type {how!r}. Expected 'inner' or 'left'.")
    if predicate not in _VALID_PREDICATES:
        raise ValueError(
            f"Invalid predicate {predicate!r}. Expected one of {_VALID_PREDICATES}."
        )
    if predicate == "dwithin" and (distance is None or distance < 0):
        raise ValueError("predicate='dwithin' requires a non-negative distance.")

    validate_crs_match(left_features, right_features, "pairwise_spatial_join")

    geom_col_left = get_geometry_column(left_features)
    geom_col_right = get_geometry_column(right_features)

    left_cols = [c for c in left_features.columns if c != geom_col_left]
    right_cols = [c for c in right_features.columns if c != geom_col_right]
    overlap_cols = set(left_cols) & set(right_cols)
    lsuf, rsuf = suffixes
    out_cols = (
        [f"{c}{lsuf}" if c in overlap_cols else c for c in left_cols]
        + [f"{c}{rsuf}" if c in overlap_cols else c for c in right_cols]
        + [geom_col_left]
    )
    template = empty_geodataframe_like(
        left_features, columns=out_cols, geometry_column=geom_col_left
    )

    if len(left_features) == 0 or (len(right_features) == 0 and how == "inner"):
        return template

    processor = PairwiseProcessor(config)
    worker = _SpatialJoinBatchWorker(
        geom_col_left=geom_col_left,
        geom_col_right=geom_col_right,
        predicate=predicate,
        how=how,
        distance=distance,
        suffixes=suffixes,
    )
    results = processor.process_pairwise(
        features1=left_features,
        features2=right_features,
        operation=worker,
        progress_callback=progress_callback,
    )
    return merge_geodataframe_results(results, template=template)
