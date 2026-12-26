"""
Pairwise - Open-source parallel geospatial processing library.

Inspired by ESRI's pairwise tools, this library provides high-performance
parallel geospatial operations backed by ``STRtree`` spatial indexing,
Shapely 2.x, and configurable thread or process pools.
"""

from .buffer import pairwise_buffer
from .clip import pairwise_clip
from .config import ParallelConfig
from .core import PairwiseProcessor
from .dissolve import pairwise_dissolve
from .erase import pairwise_erase
from .integrate import pairwise_integrate
from .intersect import pairwise_intersect
from .simplify import pairwise_simplify
from .spatial_join import pairwise_spatial_join
from .symmetric_difference import pairwise_symmetric_difference
from .union import pairwise_union

__version__ = "0.2.0"
__all__ = [
    "PairwiseProcessor",
    "ParallelConfig",
    "pairwise_buffer",
    "pairwise_clip",
    "pairwise_dissolve",
    "pairwise_erase",
    "pairwise_integrate",
    "pairwise_intersect",
    "pairwise_simplify",
    "pairwise_spatial_join",
    "pairwise_symmetric_difference",
    "pairwise_union",
]
