import unittest

import ray

from rllib.algorithms.registry import ALGORITHMS


class TestAlgorithmImport(unittest.TestCase):
    def setUp(self):
        ray.init()

    def tearDown(self):
        ray.shutdown()

    def test_algo_import(self):
        for func in ALGORITHMS.values():
            func()


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main(["-v", __file__]))
