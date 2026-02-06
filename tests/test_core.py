"""
Unit tests for the core PairwiseProcessor.
"""

import unittest
from pairwise.core import PairwiseProcessor
from pairwise.config import ParallelConfig


# Module-level functions for pickling compatibility with multiprocessing
def double_batch(batch):
    """Double each item in batch."""
    return [x * 2 for x in batch]


def square_batch(batch):
    """Square each item in batch."""
    return [x ** 2 for x in batch]


def identity_batch(batch):
    """Return batch unchanged."""
    return batch


def pairwise_sum_batch(batch1, features2):
    """Sum each item in batch with sum of features2."""
    sum2 = sum(features2)
    return [x + sum2 for x in batch1]


def merge_results_flat(results):
    """Merge results by flattening list of lists."""
    return [item for sublist in results for item in sublist]


class TestPairwiseProcessor(unittest.TestCase):
    """Test cases for PairwiseProcessor class."""
    
    def test_initialization(self):
        """Test processor initialization."""
        processor = PairwiseProcessor()
        self.assertIsNotNone(processor.config)
        
        config = ParallelConfig(factor=2)
        processor = PairwiseProcessor(config)
        self.assertEqual(processor.config.num_processes, 2)
    
    def test_create_batches(self):
        """Test batch creation."""
        processor = PairwiseProcessor()
        
        # Test with list
        features = list(range(10))
        batches = processor._create_batches(features, batch_size=3)
        self.assertEqual(len(batches), 4)  # 3+3+3+1
        self.assertEqual(batches[0], [0, 1, 2])
        self.assertEqual(batches[-1], [9])
        
        # Test with different batch size
        batches = processor._create_batches(features, batch_size=5)
        self.assertEqual(len(batches), 2)  # 5+5
    
    def test_process_features_simple(self):
        """Test simple feature processing."""
        processor = PairwiseProcessor(ParallelConfig(factor=2))
        
        # Simple doubling operation
        features = list(range(10))
        
        results = processor.process_features(
            features=features,
            operation=double_batch
        )
        
        # Results should be list of lists
        self.assertIsInstance(results, list)
        # Flatten and verify
        flattened = [item for sublist in results for item in sublist]
        self.assertEqual(flattened, [x * 2 for x in features])
    
    def test_process_features_with_merge(self):
        """Test feature processing with merge function."""
        processor = PairwiseProcessor(ParallelConfig(factor=2))
        
        features = list(range(10))
        
        result = processor.process_features(
            features=features,
            operation=double_batch,
            merge_function=merge_results_flat
        )
        
        self.assertEqual(result, [x * 2 for x in features])
    
    def test_single_process_mode(self):
        """Test single process mode."""
        processor = PairwiseProcessor(ParallelConfig(factor=1))
        
        features = list(range(5))
        
        result = processor.process_features(
            features=features,
            operation=square_batch,
            merge_function=merge_results_flat
        )
        
        self.assertEqual(result, [0, 1, 4, 9, 16])
    
    def test_process_pairwise(self):
        """Test pairwise processing."""
        processor = PairwiseProcessor(ParallelConfig(factor=2))
        
        features1 = [1, 2, 3]
        features2 = [10, 20, 30]
        
        result = processor.process_pairwise(
            features1=features1,
            features2=features2,
            operation=pairwise_sum_batch,
            merge_function=merge_results_flat
        )
        
        # Each item in features1 should be added to 60 (10+20+30)
        self.assertEqual(result, [61, 62, 63])
    
    def test_custom_batch_size(self):
        """Test custom batch size."""
        processor = PairwiseProcessor(ParallelConfig(factor=4))
        
        features = list(range(20))
        
        # Use custom batch size of 5
        results = processor.process_features(
            features=features,
            operation=identity_batch,
            batch_size=5
        )
        
        # Should have 4 batches of 5
        self.assertEqual(len(results), 4)
        for batch in results:
            self.assertEqual(len(batch), 5)


if __name__ == "__main__":
    unittest.main()
