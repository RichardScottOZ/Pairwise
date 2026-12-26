"""
Pairwise integrate implementation.

Provides ``pairwise_integrate``, inspired by ESRI's Pairwise Integrate tool,
which snaps vertices within a given tolerance to shared cluster centroids
so nearby features become coincident cleanly and symmetrically.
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


def _extract_unique_vertices(geometries: list[Any]) -> list[tuple[float, float]]:
    """Extract unique 2D vertex coordinates across all geometries."""
    import shapely

    coords_set: set[tuple[float, float]] = set()
    for geom in geometries:
        if geom is None or geom.is_empty:
            continue
        arr = shapely.get_coordinates(geom)
        for x, y in arr:
            coords_set.add((float(x), float(y)))
    return list(coords_set)


def _build_vertex_cluster_map(
    geometries: list[Any], tolerance: float
) -> dict[tuple[float, float], tuple[float, float]]:
    """
    Group vertices within ``tolerance`` using an ``STRtree`` (``dwithin``)
    and union-find, returning a mapping from each displaced vertex to its
    cluster centroid ``(mean_x, mean_y)``.
    """
    from shapely.geometry import Point
    from shapely.strtree import STRtree

    unique_coords = _extract_unique_vertices(geometries)
    n = len(unique_coords)
    if n <= 1 or tolerance <= 0:
        return {}

    points = [Point(x, y) for x, y in unique_coords]
    tree = STRtree(points)

    # Disjoint-set union (union-find) to build connected vertex clusters
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    # Vectorized spatial query: find all vertex pairs within tolerance
    left_idx, right_idx = tree.query(points, predicate="dwithin", distance=tolerance)
    for i, j in zip(left_idx, right_idx, strict=True):
        ii, jj = int(i), int(j)
        if ii < jj:
            union(ii, jj)

    clusters: dict[int, list[int]] = {}
    for idx in range(n):
        root = find(idx)
        clusters.setdefault(root, []).append(idx)

    coord_map: dict[tuple[float, float], tuple[float, float]] = {}
    for members in clusters.values():
        if len(members) <= 1:
            continue
        mean_x = sum(unique_coords[m][0] for m in members) / len(members)
        mean_y = sum(unique_coords[m][1] for m in members) / len(members)
        target = (mean_x, mean_y)
        for m in members:
            orig = unique_coords[m]
            if orig != target:
                coord_map[orig] = target

    return coord_map


def _apply_coord_map(
    geom: Any, coord_map: dict[tuple[float, float], tuple[float, float]]
) -> Any:
    """Rewrite a Shapely geometry's vertices according to ``coord_map``."""
    import shapely

    if geom is None or geom.is_empty or not coord_map:
        return geom

    def _remap_coords(coords: Any) -> Any:
        out = coords.copy()
        for idx in range(len(out)):
            mapped = coord_map.get((float(out[idx, 0]), float(out[idx, 1])))
            if mapped is not None:
                out[idx, 0] = mapped[0]
                out[idx, 1] = mapped[1]
        return out

    return shapely.transform(geom, _remap_coords)


class _IntegrateBatchWorker:
    """Picklable batch worker that applies the shared vertex cluster map."""

    def __init__(self, input_type: str, geom_col: str) -> None:
        self.input_type = input_type
        self.geom_col = geom_col

    def __call__(
        self,
        batch: Any,
        coord_map: dict[tuple[float, float], tuple[float, float]],
    ) -> Any:
        if not coord_map:
            return batch.copy() if self.input_type == "geopandas" else list(batch)

        if self.input_type == "geopandas":
            batch_copy = batch.copy()
            batch_copy[self.geom_col] = [
                _apply_coord_map(g, coord_map) for g in batch_copy[self.geom_col]
            ]
            return batch_copy

        return [_apply_coord_map(g, coord_map) for g in batch]


def pairwise_integrate(
    features: Any,
    tolerance: float,
    config: ParallelConfig | None = None,
    progress_callback: ProgressCallback | None = None,
) -> Any:
    """
    Adjust feature vertices within tolerance for geometric alignment using
    symmetric XY vertex clustering and parallel processing.

    Vertices across features that fall within ``tolerance`` of each other are
    grouped into connected clusters (via ``STRtree`` ``dwithin`` + union-find)
    and snapped symmetrically to each cluster's centroid coordinate, ensuring
    coincident vertices with zero positional drift between workers.

    Parameters
    ----------
    features : GeoDataFrame or Sequence[BaseGeometry]
        Input features to integrate.
    tolerance : float
        Distance tolerance for snapping nearby vertices together (must be >= 0).
    config : ParallelConfig, optional
        Parallel processing configuration.
    progress_callback : Callable[[int, int], None], optional
        Optional callback ``(completed_batches, total_batches)``.

    Returns
    -------
    GeoDataFrame or list
        Integrated features with aligned vertices, matching the input type.
    """
    if tolerance < 0:
        raise ValueError(f"tolerance must be >= 0, got {tolerance}")

    processor = PairwiseProcessor(config)
    input_type = detect_input_type(features)

    if input_type == "geopandas":
        warn_if_geographic_crs(features, "pairwise_integrate")
        geom_col = get_geometry_column(features)
        if len(features) == 0:
            return empty_geodataframe_like(features)
        all_geoms = list(features[geom_col])
    else:
        geom_col = "geometry"
        all_geoms = list(features)
        if not all_geoms:
            return []

    coord_map = _build_vertex_cluster_map(all_geoms, tolerance)

    worker = _IntegrateBatchWorker(input_type=input_type, geom_col=geom_col)
    results = processor.process_pairwise(
        features1=features if input_type == "geopandas" else all_geoms,
        features2=coord_map,
        operation=worker,
        progress_callback=progress_callback,
    )

    if input_type == "geopandas":
        return merge_geodataframe_results(results, template=features)
    return merge_list_results(results)
