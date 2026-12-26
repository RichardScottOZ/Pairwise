"""
Configuration module for parallel processing parameters.
"""

from __future__ import annotations

import multiprocessing
from typing import Literal

BackendType = Literal["auto", "threads", "processes"]
FactorType = int | float | str | None

_VALID_BACKENDS = ("auto", "threads", "processes")


class ParallelConfig:
    """
    Configuration for parallel processing.

    Similar to ESRI's Parallel Processing Factor environment setting,
    this class manages how many CPU cores, which execution backend, and
    what minimum workload threshold are used for parallel processing.

    Parameters
    ----------
    factor : int, float, str, or None, default None
        Controls the number of workers to use:
        - ``None`` or ``"auto"``: Use all available CPU cores
        - ``0``, ``"0"``, or ``"0%"``: Disable parallel processing (1 worker)
        - positive ``int``: Use this many workers (capped at available cores)
        - ``float`` in ``(0.0, 1.0]``: Use this fraction of available cores
        - ``str`` percentage like ``"50%"`` in ``[0%, 100%]`` or integer string
    backend : {"auto", "threads", "processes"}, default "auto"
        Parallel execution backend:
        - ``"auto"``: Uses threads (fast startup, no pickle overhead, ideal for
          Shapely 2.x / GEOS C operations that release the GIL)
        - ``"threads"``: Always use ``concurrent.futures.ThreadPoolExecutor``
        - ``"processes"``: Always use ``multiprocessing.Pool`` (best for
          pure-Python CPU-bound custom operations)
    min_features : int, default 100
        Minimum number of input features required before spawning parallel
        workers. Datasets smaller than this run sequentially in-process to
        avoid pool overhead. Set to ``0`` or ``1`` to force parallel execution
        on small datasets.
    """

    def __init__(
        self,
        factor: FactorType = None,
        backend: BackendType = "auto",
        min_features: int = 100,
    ) -> None:
        if backend not in _VALID_BACKENDS:
            raise ValueError(
                f"Invalid backend {backend!r}. Expected one of {_VALID_BACKENDS}."
            )
        if isinstance(min_features, bool) or not isinstance(min_features, int) or min_features < 0:
            raise ValueError(
                f"min_features must be a non-negative integer, got {min_features!r}"
            )

        self._backend: BackendType = backend
        self._min_features: int = min_features
        self._factor: FactorType = None
        self._num_processes: int = 1
        # Validate and compute worker count via the property setter
        self.factor = factor

    @property
    def factor(self) -> FactorType:
        """Parallel processing factor specification."""
        return self._factor

    @factor.setter
    def factor(self, value: FactorType) -> None:
        self._num_processes = self._resolve_num_processes(value)
        self._factor = value

    @property
    def backend(self) -> BackendType:
        """Configured execution backend ('auto', 'threads', or 'processes')."""
        return self._backend

    @property
    def resolved_backend(self) -> Literal["threads", "processes"]:
        """Concrete execution backend after resolving 'auto'."""
        if self._backend == "auto":
            return "threads"
        return self._backend

    @property
    def min_features(self) -> int:
        """Minimum number of features before parallel workers are used."""
        return self._min_features

    @property
    def num_processes(self) -> int:
        """
        Return the resolved number of workers to use.

        Returns
        -------
        int
            Number of workers (at least 1, capped at available CPU cores).
        """
        return self._num_processes

    @staticmethod
    def _resolve_num_processes(factor: FactorType) -> int:
        max_cores = max(1, multiprocessing.cpu_count())

        if factor is None:
            return max_cores

        if isinstance(factor, bool):
            raise ValueError(
                f"Invalid factor: boolean {factor!r} is not allowed. "
                "Use an int, float, str, or None."
            )

        if isinstance(factor, int):
            if factor < 0:
                raise ValueError(f"Factor as int must be >= 0, got {factor}")
            if factor == 0:
                return 1
            return min(factor, max_cores)

        if isinstance(factor, float):
            if 0.0 < factor <= 1.0:
                return max(1, min(max_cores, int(max_cores * factor)))
            raise ValueError(
                f"Factor as float must be between 0.0 and 1.0, got {factor}"
            )

        if isinstance(factor, str):
            cleaned = factor.strip()
            if cleaned.lower() == "auto":
                return max_cores
            if cleaned.endswith("%"):
                try:
                    percent = float(cleaned[:-1].strip())
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid percentage factor: {factor!r}"
                    ) from exc
                if not (0.0 <= percent <= 100.0):
                    raise ValueError(
                        f"Percentage factor must be between 0% and 100%, got {factor!r}"
                    )
                if percent == 0.0:
                    return 1
                return max(1, min(max_cores, int(max_cores * percent / 100.0)))
            try:
                int_val = int(cleaned)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid string factor {factor!r}. Expected 'auto', an integer, or a percentage like '50%'."
                ) from exc
            if int_val < 0:
                raise ValueError(f"Factor as int must be >= 0, got {int_val}")
            if int_val == 0:
                return 1
            return min(int_val, max_cores)

        raise ValueError(f"Invalid factor type: {type(factor).__name__}")

    def __repr__(self) -> str:
        return (
            f"ParallelConfig(factor={self._factor!r}, "
            f"num_processes={self._num_processes}, "
            f"backend={self._backend!r})"
        )
