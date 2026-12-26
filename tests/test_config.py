"""
Unit tests for ParallelConfig.
"""

import multiprocessing
import unittest

from pairwise.config import ParallelConfig


class TestParallelConfig(unittest.TestCase):
    """Test cases for ParallelConfig class."""

    def test_default_config(self):
        config = ParallelConfig()
        self.assertEqual(config.num_processes, multiprocessing.cpu_count())
        self.assertEqual(config.backend, "auto")
        self.assertEqual(config.resolved_backend, "threads")

    def test_auto_config(self):
        config = ParallelConfig(factor="auto")
        self.assertEqual(config.num_processes, multiprocessing.cpu_count())
        self.assertEqual(ParallelConfig(factor=" AUTO ").num_processes, multiprocessing.cpu_count())

    def test_zero_disables_parallel(self):
        self.assertEqual(ParallelConfig(factor=0).num_processes, 1)
        self.assertEqual(ParallelConfig(factor="0").num_processes, 1)
        self.assertEqual(ParallelConfig(factor="0%").num_processes, 1)

    def test_integer_factor(self):
        max_cores = multiprocessing.cpu_count()
        config = ParallelConfig(factor=2)
        self.assertEqual(config.num_processes, min(2, max_cores))

        config_capped = ParallelConfig(factor=max_cores * 2)
        self.assertEqual(config_capped.num_processes, max_cores)

        config_str = ParallelConfig(factor="2")
        self.assertEqual(config_str.num_processes, min(2, max_cores))

    def test_float_factor(self):
        max_cores = multiprocessing.cpu_count()
        config = ParallelConfig(factor=0.5)
        self.assertEqual(config.num_processes, max(1, int(max_cores * 0.5)))

        self.assertGreaterEqual(ParallelConfig(factor=0.1).num_processes, 1)
        self.assertEqual(ParallelConfig(factor=1.0).num_processes, max_cores)

    def test_percentage_string(self):
        max_cores = multiprocessing.cpu_count()
        self.assertEqual(
            ParallelConfig(factor="50%").num_processes,
            max(1, int(max_cores * 0.5)),
        )
        self.assertEqual(
            ParallelConfig(factor="75%").num_processes,
            max(1, int(max_cores * 0.75)),
        )
        self.assertEqual(ParallelConfig(factor="100%").num_processes, max_cores)

    def test_dynamic_factor_mutation(self):
        config = ParallelConfig(factor=1)
        self.assertEqual(config.num_processes, 1)
        config.factor = 2
        self.assertEqual(config.num_processes, min(2, multiprocessing.cpu_count()))

    def test_invalid_factors_raise(self):
        invalid_values = [
            1.5,
            -0.5,
            0.0,
            -1,
            True,
            False,
            "150%",
            "-10%",
            "abc",
            "abc%",
            "-2",
            [2],
        ]
        for bad in invalid_values:
            with self.subTest(factor=bad):
                with self.assertRaises(ValueError):
                    ParallelConfig(factor=bad)

    def test_backend_options(self):
        self.assertEqual(ParallelConfig(backend="threads").resolved_backend, "threads")
        self.assertEqual(ParallelConfig(backend="processes").resolved_backend, "processes")
        with self.assertRaises(ValueError):
            ParallelConfig(backend="invalid")  # type: ignore[arg-type]

    def test_min_features_validation(self):
        self.assertEqual(ParallelConfig(min_features=0).min_features, 0)
        self.assertEqual(ParallelConfig(min_features=50).min_features, 50)
        for bad in (-1, True, "10"):
            with self.subTest(min_features=bad):
                with self.assertRaises(ValueError):
                    ParallelConfig(min_features=bad)  # type: ignore[arg-type]

    def test_repr(self):
        config = ParallelConfig(factor=2, backend="threads")
        repr_str = repr(config)
        self.assertIn("ParallelConfig", repr_str)
        self.assertIn("factor=2", repr_str)
        self.assertIn("threads", repr_str)


if __name__ == "__main__":
    unittest.main()
