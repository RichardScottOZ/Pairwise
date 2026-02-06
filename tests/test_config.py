"""
Unit tests for the pairwise library.

Run with: python -m pytest tests/
"""

import unittest
import multiprocessing
from pairwise.config import ParallelConfig


class TestParallelConfig(unittest.TestCase):
    """Test cases for ParallelConfig class."""
    
    def test_default_config(self):
        """Test default configuration uses all cores."""
        config = ParallelConfig()
        self.assertEqual(config.num_processes, multiprocessing.cpu_count())
    
    def test_auto_config(self):
        """Test 'auto' string uses all cores."""
        config = ParallelConfig(factor="auto")
        self.assertEqual(config.num_processes, multiprocessing.cpu_count())
    
    def test_integer_factor(self):
        """Test integer factor sets exact number of processes."""
        config = ParallelConfig(factor=2)
        self.assertEqual(config.num_processes, 2)
        
        # Test capping at max cores
        max_cores = multiprocessing.cpu_count()
        config = ParallelConfig(factor=max_cores * 2)
        self.assertEqual(config.num_processes, max_cores)
    
    def test_float_factor(self):
        """Test float factor calculates percentage of cores."""
        max_cores = multiprocessing.cpu_count()
        config = ParallelConfig(factor=0.5)
        expected = max(1, int(max_cores * 0.5))
        self.assertEqual(config.num_processes, expected)
        
        # Test bounds
        config = ParallelConfig(factor=0.1)
        self.assertGreaterEqual(config.num_processes, 1)
        
        config = ParallelConfig(factor=1.0)
        self.assertEqual(config.num_processes, max_cores)
    
    def test_percentage_string(self):
        """Test percentage string factor."""
        max_cores = multiprocessing.cpu_count()
        config = ParallelConfig(factor="50%")
        expected = max(1, int(max_cores * 0.5))
        self.assertEqual(config.num_processes, expected)
        
        config = ParallelConfig(factor="75%")
        expected = max(1, int(max_cores * 0.75))
        self.assertEqual(config.num_processes, expected)
    
    def test_invalid_float(self):
        """Test that invalid float raises error."""
        with self.assertRaises(ValueError):
            config = ParallelConfig(factor=1.5)
            _ = config.num_processes
        
        with self.assertRaises(ValueError):
            config = ParallelConfig(factor=-0.5)
            _ = config.num_processes
    
    def test_repr(self):
        """Test string representation."""
        config = ParallelConfig(factor=2)
        repr_str = repr(config)
        self.assertIn("ParallelConfig", repr_str)
        self.assertIn("factor=2", repr_str)


if __name__ == "__main__":
    unittest.main()
