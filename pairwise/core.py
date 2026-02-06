"""
Core parallel processing module for geospatial operations.

This module implements the core pairwise parallel processing logic,
dividing datasets into batches and processing them across multiple CPU cores.
"""

import multiprocessing
from multiprocessing import Pool
from typing import Any, Callable, List, Optional
import numpy as np

from .config import ParallelConfig


class _BatchOperationWrapper:
    """
    Wrapper class for pairwise operations to avoid pickle issues.
    
    This class wraps an operation and second feature set so they can be
    pickled properly by multiprocessing.
    """
    
    def __init__(self, operation: Callable, features2: Any):
        self.operation = operation
        self.features2 = features2
    
    def __call__(self, batch):
        return self.operation(batch, self.features2)


class PairwiseProcessor:
    """
    Core processor for parallel geospatial operations.
    
    This class implements the batch processing and parallel execution
    pattern used by ESRI's pairwise tools.
    """
    
    def __init__(self, config: Optional[ParallelConfig] = None):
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
        operation: Callable,
        batch_size: Optional[int] = None,
        merge_function: Optional[Callable] = None
    ) -> Any:
        """
        Process features in parallel batches.
        
        Parameters
        ----------
        features : Any
            Input features to process (e.g., GeoDataFrame, list of geometries)
        operation : Callable
            Function to apply to each batch. Should accept a batch of features
            and return processed results.
        batch_size : int, optional
            Number of features per batch. If None, automatically calculated
            based on number of processes.
        merge_function : Callable, optional
            Function to merge results from all batches. If None, returns list
            of results.
        
        Returns
        -------
        Any
            Merged results from all batches, or list of batch results if
            merge_function is None.
        """
        num_processes = self.config.num_processes
        
        # Calculate batch size if not provided
        if batch_size is None:
            total_features = len(features)
            batch_size = max(1, total_features // num_processes)
        
        # Create batches
        batches = self._create_batches(features, batch_size)
        
        # Process batches in parallel
        if num_processes == 1:
            # Single process mode (useful for debugging)
            results = [operation(batch) for batch in batches]
        else:
            # Multi-process mode
            with Pool(processes=num_processes) as pool:
                results = pool.map(operation, batches)
        
        # Merge results if merge function provided
        if merge_function is not None:
            return merge_function(results)
        
        return results
    
    def _create_batches(self, features: Any, batch_size: int) -> List[Any]:
        """
        Divide features into batches for parallel processing.
        
        Parameters
        ----------
        features : Any
            Input features to batch
        batch_size : int
            Number of features per batch
        
        Returns
        -------
        List[Any]
            List of feature batches
        """
        # Try to get length
        try:
            total = len(features)
        except TypeError:
            # If features doesn't support len(), convert to list
            features = list(features)
            total = len(features)
        
        batches = []
        for i in range(0, total, batch_size):
            batch = features[i:i + batch_size]
            batches.append(batch)
        
        return batches
    
    def process_pairwise(
        self,
        features1: Any,
        features2: Optional[Any],
        operation: Callable,
        merge_function: Optional[Callable] = None
    ) -> Any:
        """
        Process pairwise operations between two feature sets.
        
        This is useful for overlay operations where features from one layer
        are compared/intersected with features from another layer.
        
        Parameters
        ----------
        features1 : Any
            First set of features
        features2 : Any, optional
            Second set of features. If None, operates on features1 with itself.
        operation : Callable
            Function to apply. Should accept (batch1, features2) and return results.
        merge_function : Callable, optional
            Function to merge results from all batches.
        
        Returns
        -------
        Any
            Merged results or list of batch results
        """
        if features2 is None:
            features2 = features1
        
        num_processes = self.config.num_processes
        total_features = len(features1)
        batch_size = max(1, total_features // num_processes)
        
        # Create batches from first feature set
        batches = self._create_batches(features1, batch_size)
        
        # Create a wrapper to avoid pickle issues
        wrapper = _BatchOperationWrapper(operation, features2)
        
        # Process in parallel
        if num_processes == 1:
            results = [wrapper(batch) for batch in batches]
        else:
            with Pool(processes=num_processes) as pool:
                results = pool.map(wrapper, batches)
        
        # Merge results if merge function provided
        if merge_function is not None:
            return merge_function(results)
        
        return results
