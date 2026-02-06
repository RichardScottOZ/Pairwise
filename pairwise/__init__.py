"""
Pairwise - Open-source implementation of parallel geospatial processing
Reverse-engineered from ESRI's pairwise functionality for open use.

This module provides parallel processing capabilities for geospatial operations
by dividing input features into batches and processing them simultaneously
across multiple CPU cores.
"""

from .core import PairwiseProcessor
from .buffer import pairwise_buffer
from .clip import pairwise_clip
from .dissolve import pairwise_dissolve
from .erase import pairwise_erase
from .intersect import pairwise_intersect
from .integrate import pairwise_integrate
from .config import ParallelConfig

__version__ = "0.1.0"
__all__ = [
    "PairwiseProcessor",
    "pairwise_buffer",
    "pairwise_clip",
    "pairwise_dissolve",
    "pairwise_erase",
    "pairwise_intersect",
    "pairwise_integrate",
    "ParallelConfig"
]
