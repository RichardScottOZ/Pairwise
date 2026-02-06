"""
Configuration module for parallel processing parameters.
"""

import multiprocessing
import os


class ParallelConfig:
    """
    Configuration for parallel processing.
    
    Similar to ESRI's Parallel Processing Factor environment setting,
    this class manages how many CPU cores are used for processing.
    """
    
    def __init__(self, factor=None):
        """
        Initialize parallel processing configuration.
        
        Parameters
        ----------
        factor : int, float, str, or None
            Controls the number of processes to use:
            - None or "auto": Use all available CPU cores
            - int: Use exactly this many processes
            - float (0.0-1.0): Use this percentage of available cores
            - str: Can be "auto", a number, or percentage like "50%"
        """
        self.factor = factor
        self._num_processes = None
    
    @property
    def num_processes(self):
        """
        Calculate and return the number of processes to use.
        
        Returns
        -------
        int
            Number of processes to use for parallel processing
        """
        if self._num_processes is not None:
            return self._num_processes
        
        max_cores = multiprocessing.cpu_count()
        
        if self.factor is None or self.factor == "auto":
            # Use all available cores
            self._num_processes = max_cores
        elif isinstance(self.factor, int):
            # Use exact number of processes
            self._num_processes = min(self.factor, max_cores)
        elif isinstance(self.factor, float):
            # Use percentage of cores
            if 0.0 < self.factor <= 1.0:
                self._num_processes = max(1, int(max_cores * self.factor))
            else:
                raise ValueError(f"Factor as float must be between 0.0 and 1.0, got {self.factor}")
        elif isinstance(self.factor, str):
            # Parse string factor
            if self.factor.lower() == "auto":
                self._num_processes = max_cores
            elif self.factor.endswith("%"):
                # Percentage string
                percent = float(self.factor.rstrip("%"))
                self._num_processes = max(1, int(max_cores * percent / 100))
            else:
                # Try to parse as number
                self._num_processes = min(int(self.factor), max_cores)
        else:
            raise ValueError(f"Invalid factor type: {type(self.factor)}")
        
        return max(1, self._num_processes)
    
    def __repr__(self):
        return f"ParallelConfig(factor={self.factor}, num_processes={self.num_processes})"
