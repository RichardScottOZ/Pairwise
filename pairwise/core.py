"""
Core parallel processing module for geospatial operations.

This module implements the core pairwise parallel processing engine,
dividing datasets into balanced batches and executing them across
thread or process pools with optional progress reporting.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import Pool
from typing import Any

from .config import ParallelConfig

ProgressCallback = Callable[[int, int], None]

# Module-level worker state used by multiprocessing Pool initializers so large
# read-only reference datasets (features2) are pickled once per worker process
# instead of once per batch.
_WORKER_OPERATION: Callable[[Any, Any], Any] | None = None
_WORKER_FEATURES2: Any = None


def _init_pairwise_worker(operation: Callable[[Any, Any], Any], features2: Any) -> None:
    """Initializer for multiprocessing workers in pairwise mode."""
    global _WORKER_OPERATION, _WORKER_FEATURES2
    _WORKER_OPERATION = operation
    _WORKER_FEATURES2 = features2


def _run_pairwise_worker(batch: Any) -> Any:
    """Execute the initialized pairwise operation on a single batch."""
    assert _WORKER_OPERATION is not None
    return _WORKER_OPERATION(batch, _WORKER_FEATURES2)


class _BatchOperationWrapper:
    """
    Picklable callable wrapper binding an operation with a second feature set.

    Kept at module level for compatibility with multiprocessing serialization.
    """

    def __init__(self, operation: Callable[[Any, Any], Any], features2: Any) -> None:
        self.operation = operation
        self.features2 = features2

    def __call__(self, batch: Any) -> Any:
        return self.operation(batch, self.features2)


class PairwiseProcessor:
    """
    Core processor for parallel geospatial operations.

    Implements balanced batch division, thread or process pool execution,
    optional progress reporting, and result merging.
    """

    def __init__(self, config: ParallelConfig | None = None) -> None:
        """
        Initialize the pairwise processor.

        Parameters
        ----------
        config : ParallelConfig, optional
            Configuration for parallel processing. If None, uses default config.
        """
        self.config = config or ParallelConfig()

    def process_features(
        self,
        features: Any,
        operation: Callable[[Any], Any],
        batch_size: int | None = None,
        merge_function: Callable[[list[Any]], Any] | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> Any:
        """
        Process features in parallel batches.

        Parameters
        ----------
        features : Any
            Input features to process (e.g., GeoDataFrame, list of geometries).
        operation : Callable
            Function to apply to each batch. When using ``backend="processes"``,
            this must be a picklable top-level function or callable object.
        batch_size : int, optional
            Number of features per batch. If None, features are split evenly
            across the configured number of workers.
        merge_function : Callable, optional
            Function to merge results from all batches. If None, returns the
            list of batch results.
        progress_callback : Callable[[int, int], None], optional
            Optional callback called as ``progress_callback(completed, total)``
            as batches finish.

        Returns
        -------
        Any
            Merged results from all batches, or list of batch results if
            ``merge_function`` is None.
        """
        features, total_features = self._materialize_with_length(features)

        if total_features == 0:
            results: list[Any] = []
            return merge_function(results) if merge_function is not None else results

        num_workers = self.config.num_processes
        if batch_size is not None:
            if batch_size <= 0:
                raise ValueError(f"batch_size must be positive, got {batch_size}")
            batches = self._create_batches(features, batch_size)
        else:
            batches = self._create_balanced_batches(features, num_workers)

        use_parallel = (
            num_workers > 1
            and len(batches) > 1
            and total_features >= self.config.min_features
        )

        if not use_parallel:
            results = self._run_sequential(batches, operation, progress_callback)
        else:
            effective_workers = min(num_workers, len(batches))
            if self.config.resolved_backend == "threads":
                results = self._run_threaded(
                    batches, operation, effective_workers, progress_callback
                )
            else:
                results = self._run_multiprocess(
                    batches, operation, effective_workers, progress_callback
                )

        if merge_function is not None:
            return merge_function(results)
        return results

    def process_pairwise(
        self,
        features1: Any,
        features2: Any | None,
        operation: Callable[[Any, Any], Any],
        batch_size: int | None = None,
        merge_function: Callable[[list[Any]], Any] | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> Any:
        """
        Process pairwise operations between two feature sets.

        Divides ``features1`` into batches and evaluates ``operation(batch, features2)``
        in parallel. In process-pool mode, ``features2`` is transmitted once per
        worker process via a pool initializer instead of once per batch.

        Parameters
        ----------
        features1 : Any
            First set of features (divided into batches).
        features2 : Any, optional
            Second set of features. If None, uses ``features1``.
        operation : Callable
            Function accepting ``(batch1, features2)`` and returning batch results.
        batch_size : int, optional
            Number of features from ``features1`` per batch.
        merge_function : Callable, optional
            Function to merge results from all batches.
        progress_callback : Callable[[int, int], None], optional
            Optional callback called as ``progress_callback(completed, total)``.

        Returns
        -------
        Any
            Merged results or list of batch results.
        """
        if features2 is None:
            features2 = features1

        features1, total_features = self._materialize_with_length(features1)

        if total_features == 0:
            results: list[Any] = []
            return merge_function(results) if merge_function is not None else results

        num_workers = self.config.num_processes
        if batch_size is not None:
            if batch_size <= 0:
                raise ValueError(f"batch_size must be positive, got {batch_size}")
            batches = self._create_batches(features1, batch_size)
        else:
            batches = self._create_balanced_batches(features1, num_workers)

        use_parallel = (
            num_workers > 1
            and len(batches) > 1
            and total_features >= self.config.min_features
        )

        if not use_parallel:
            wrapper = _BatchOperationWrapper(operation, features2)
            results = self._run_sequential(batches, wrapper, progress_callback)
        else:
            effective_workers = min(num_workers, len(batches))
            if self.config.resolved_backend == "threads":
                wrapper = _BatchOperationWrapper(operation, features2)
                results = self._run_threaded(
                    batches, wrapper, effective_workers, progress_callback
                )
            else:
                results = self._run_multiprocess_pairwise(
                    batches,
                    operation,
                    features2,
                    effective_workers,
                    progress_callback,
                )

        if merge_function is not None:
            return merge_function(results)
        return results

    @staticmethod
    def _materialize_with_length(features: Any) -> tuple[Any, int]:
        """Return ``(features, length)``, converting unsized iterables to a list."""
        try:
            return features, len(features)
        except TypeError:
            materialized = list(features)
            return materialized, len(materialized)

    @staticmethod
    def _slice_features(features: Any, start: int, end: int) -> Any:
        """Slice features using ``.iloc`` for pandas/GeoPandas or standard slicing."""
        if hasattr(features, "iloc"):
            return features.iloc[start:end]
        return features[start:end]

    def _create_batches(self, features: Any, batch_size: int) -> list[Any]:
        """
        Divide features into fixed-size batches.

        Parameters
        ----------
        features : Any
            Input features to batch.
        batch_size : int
            Maximum number of features per batch.

        Returns
        -------
        List[Any]
            List of feature batches.
        """
        features, total = self._materialize_with_length(features)
        if total == 0:
            return []

        return [
            self._slice_features(features, i, min(i + batch_size, total))
            for i in range(0, total, batch_size)
        ]

    def _create_balanced_batches(self, features: Any, num_batches: int) -> list[Any]:
        """
        Divide features as evenly as possible into up to ``num_batches`` batches.

        Unlike integer floor division, remainder items are distributed across
        the first ``total % num_batches`` batches so no extra tiny tail batch
        is created.
        """
        features, total = self._materialize_with_length(features)
        if total == 0:
            return []

        n = max(1, min(num_batches, total))
        base, rem = divmod(total, n)
        batches: list[Any] = []
        start = 0
        for idx in range(n):
            size = base + (1 if idx < rem else 0)
            batches.append(self._slice_features(features, start, start + size))
            start += size
        return batches

    @staticmethod
    def _run_sequential(
        batches: list[Any],
        operation: Callable[[Any], Any],
        progress_callback: ProgressCallback | None,
    ) -> list[Any]:
        total = len(batches)
        results: list[Any] = []
        for idx, batch in enumerate(batches, start=1):
            results.append(operation(batch))
            if progress_callback is not None:
                progress_callback(idx, total)
        return results

    @staticmethod
    def _run_threaded(
        batches: list[Any],
        operation: Callable[[Any], Any],
        num_workers: int,
        progress_callback: ProgressCallback | None,
    ) -> list[Any]:
        total = len(batches)
        results: list[Any] = [None] * total
        completed = 0
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            future_to_idx = {
                executor.submit(operation, batch): idx
                for idx, batch in enumerate(batches)
            }
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                results[idx] = future.result()
                completed += 1
                if progress_callback is not None:
                    progress_callback(completed, total)
        return results

    @staticmethod
    def _run_multiprocess(
        batches: list[Any],
        operation: Callable[[Any], Any],
        num_workers: int,
        progress_callback: ProgressCallback | None,
    ) -> list[Any]:
        total = len(batches)
        with Pool(processes=num_workers) as pool:
            if progress_callback is None:
                return pool.map(operation, batches)
            results: list[Any] = []
            for completed, res in enumerate(pool.imap(operation, batches), start=1):
                results.append(res)
                progress_callback(completed, total)
            return results

    @staticmethod
    def _run_multiprocess_pairwise(
        batches: list[Any],
        operation: Callable[[Any, Any], Any],
        features2: Any,
        num_workers: int,
        progress_callback: ProgressCallback | None,
    ) -> list[Any]:
        total = len(batches)
        with Pool(
            processes=num_workers,
            initializer=_init_pairwise_worker,
            initargs=(operation, features2),
        ) as pool:
            if progress_callback is None:
                return pool.map(_run_pairwise_worker, batches)
            results: list[Any] = []
            for completed, res in enumerate(
                pool.imap(_run_pairwise_worker, batches), start=1
            ):
                results.append(res)
                progress_callback(completed, total)
            return results
