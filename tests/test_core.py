"""
Unit tests for the core PairwiseProcessor.
"""

import unittest

from pairwise.config import ParallelConfig
from pairwise.core import PairwiseProcessor


# Module-level functions for pickling compatibility with backend="processes"
def double_batch(batch):
    return [x * 2 for x in batch]


def square_batch(batch):
    return [x**2 for x in batch]


def identity_batch(batch):
    return batch


def pairwise_sum_batch(batch1, features2):
    sum2 = sum(features2)
    return [x + sum2 for x in batch1]


def merge_results_flat(results):
    return [item for sublist in results for item in sublist]


class TestPairwiseProcessor(unittest.TestCase):
    """Test cases for PairwiseProcessor class."""

    def test_initialization(self):
        processor = PairwiseProcessor()
        self.assertIsNotNone(processor.config)

        config = ParallelConfig(factor=2)
        processor = PairwiseProcessor(config)
        self.assertEqual(processor.config.num_processes, 2)

    def test_create_batches_fixed_size(self):
        processor = PairwiseProcessor()
        features = list(range(10))

        batches = processor._create_batches(features, batch_size=3)
        self.assertEqual(len(batches), 4)
        self.assertEqual(batches[0], [0, 1, 2])
        self.assertEqual(batches[-1], [9])

        batches = processor._create_batches(features, batch_size=5)
        self.assertEqual(len(batches), 2)

    def test_create_balanced_batches(self):
        processor = PairwiseProcessor()
        batches = processor._create_balanced_batches(list(range(10)), num_batches=3)
        self.assertEqual([len(b) for b in batches], [4, 3, 3])
        self.assertEqual(merge_results_flat(batches), list(range(10)))

        # Fewer items than workers creates only len(items) batches
        batches_small = processor._create_balanced_batches([1, 2], num_batches=8)
        self.assertEqual(batches_small, [[1], [2]])

    def test_empty_and_generator_inputs(self):
        processor = PairwiseProcessor(ParallelConfig(factor=2, min_features=1))

        self.assertEqual(
            processor.process_features([], double_batch, merge_function=merge_results_flat),
            [],
        )
        self.assertEqual(
            processor.process_pairwise([], [1, 2], pairwise_sum_batch, merge_function=merge_results_flat),
            [],
        )

        # Unsized generator input
        gen = (x for x in range(6))
        result = processor.process_features(gen, double_batch, merge_function=merge_results_flat)
        self.assertEqual(result, [0, 2, 4, 6, 8, 10])

    def test_process_features_all_backends(self):
        features = list(range(12))
        expected = [x * 2 for x in features]

        for backend in ("threads", "processes"):
            with self.subTest(backend=backend):
                processor = PairwiseProcessor(
                    ParallelConfig(factor=2, backend=backend, min_features=1)
                )
                result = processor.process_features(
                    features=features,
                    operation=double_batch,
                    merge_function=merge_results_flat,
                )
                self.assertEqual(result, expected)

    def test_single_process_mode(self):
        processor = PairwiseProcessor(ParallelConfig(factor=1))
        result = processor.process_features(
            features=list(range(5)),
            operation=square_batch,
            merge_function=merge_results_flat,
        )
        self.assertEqual(result, [0, 1, 4, 9, 16])

    def test_process_pairwise_all_backends(self):
        features1 = [1, 2, 3, 4]
        features2 = [10, 20, 30]
        expected = [61, 62, 63, 64]

        for backend in ("threads", "processes"):
            with self.subTest(backend=backend):
                processor = PairwiseProcessor(
                    ParallelConfig(factor=2, backend=backend, min_features=1)
                )
                result = processor.process_pairwise(
                    features1=features1,
                    features2=features2,
                    operation=pairwise_sum_batch,
                    merge_function=merge_results_flat,
                )
                self.assertEqual(result, expected)

    def test_custom_batch_size_and_validation(self):
        processor = PairwiseProcessor(ParallelConfig(factor=4, min_features=1))
        results = processor.process_features(
            features=list(range(20)),
            operation=identity_batch,
            batch_size=5,
        )
        self.assertEqual(len(results), 4)
        for batch in results:
            self.assertEqual(len(batch), 5)

        with self.assertRaises(ValueError):
            processor.process_features([1, 2, 3], identity_batch, batch_size=0)

    def test_progress_callback_all_modes(self):
        features = list(range(12))
        configs = [
            ParallelConfig(factor=1),
            ParallelConfig(factor=3, backend="threads", min_features=1),
            ParallelConfig(factor=2, backend="processes", min_features=1),
        ]
        for cfg in configs:
            with self.subTest(config=cfg):
                events = []
                processor = PairwiseProcessor(cfg)
                result = processor.process_features(
                    features=features,
                    operation=double_batch,
                    batch_size=3,
                    merge_function=merge_results_flat,
                    progress_callback=lambda done, total, ev=events: ev.append((done, total)),
                )
                self.assertEqual(result, [x * 2 for x in features])
                self.assertEqual(events, [(1, 4), (2, 4), (3, 4), (4, 4)])


if __name__ == "__main__":
    unittest.main()
