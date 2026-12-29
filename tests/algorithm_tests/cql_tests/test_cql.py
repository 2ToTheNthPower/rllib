from pathlib import Path

import pytest
import ray

from rllib.algorithms.cql import CQLConfig
from rllib.core import DEFAULT_MODULE_ID
from rllib.utils.metrics import LEARNER_RESULTS

DATA_PATH = (
    Path(__file__).parents[2] / "offline_rl_tests/data/pendulum/pendulum-v1_enormous"
)


@pytest.fixture(scope="module", autouse=True)
def ray_cluster():
    ray.init()
    yield
    ray.shutdown()


@pytest.mark.parametrize("num_iters", [1, 2])
def test_training_step_with_local_learner(num_iters):
    """CQL must train on single batches (1 iter) and data iterators (>1 iters)."""
    config = (
        CQLConfig()
        .environment("Pendulum-v1")
        .offline_data(
            input_=[DATA_PATH.as_posix()],
            dataset_num_iters_per_learner=num_iters,
        )
        .learners(num_learners=0)
        .training(
            train_batch_size_per_learner=64,
            lr=None,
            actor_lr=1e-4,
            critic_lr=1e-4,
            alpha_lr=1e-4,
        )
        .evaluation(evaluation_interval=None)
    )
    algo = config.build()
    try:
        for _ in range(2):
            results = algo.train()
        assert "qf_loss" in results[LEARNER_RESULTS][DEFAULT_MODULE_ID]
    finally:
        algo.stop()


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main(["-v", __file__]))
