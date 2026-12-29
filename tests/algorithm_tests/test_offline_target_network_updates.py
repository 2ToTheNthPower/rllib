"""Target networks must keep pace with gradient steps, not with `update()` calls."""

from pathlib import Path
from unittest import mock

import gymnasium as gym
import numpy as np
import pytest
import ray

from rllib.algorithms.cql import CQLConfig
from rllib.algorithms.dqn import dqn_learner
from rllib.algorithms.iql import IQLConfig
from rllib.core import DEFAULT_MODULE_ID

DATA_PATH = (
    Path(__file__).parents[1] / "offline_rl_tests/data/pendulum/pendulum-v1_enormous"
)
BATCH_SIZE = 64


@pytest.fixture(scope="module", autouse=True)
def ray_cluster():
    ray.init(num_cpus=4, include_dashboard=False)
    yield
    ray.shutdown()


@pytest.mark.parametrize("config_cls", [CQLConfig, IQLConfig])
@pytest.mark.parametrize(
    "num_iters, target_network_update_freq, expected_updates",
    [
        (1, 0, 2),
        # Data iterators: 2 training steps with 4 gradient steps (256 timesteps) each.
        (4, 0, 8),
        (4, 1, 8),
        (4, 2 * BATCH_SIZE, 4),
        (4, 100_000, 0),
    ],
)
def test_target_network_updates_per_gradient_step(
    config_cls, num_iters, target_network_update_freq, expected_updates
):
    config = (
        config_cls()
        .environment(
            "Pendulum-v1",
            observation_space=gym.spaces.Box(
                np.array([-1.0, -1.0, -8.0], np.float32),
                np.array([1.0, 1.0, 8.0], np.float32),
            ),
            action_space=gym.spaces.Box(-2.0, 2.0, (1,), np.float32),
        )
        .offline_data(
            input_=[DATA_PATH.as_posix()],
            dataset_num_iters_per_learner=num_iters,
        )
        .learners(num_learners=0)
        .training(
            train_batch_size_per_learner=BATCH_SIZE,
            target_network_update_freq=target_network_update_freq,
            lr=None,
            actor_lr=1e-4,
            critic_lr=1e-4,
        )
        .evaluation(evaluation_interval=None)
    )
    algo = config.build()
    try:
        learner = algo.learner_group._learner
        module = learner.module[DEFAULT_MODULE_ID].unwrapped()
        num_nets = len(list(module.get_target_network_pairs()))
        with (
            mock.patch.object(
                dqn_learner,
                "update_target_network",
                wraps=dqn_learner.update_target_network,
            ) as update_target_network,
            mock.patch.object(learner, "_update", wraps=learner._update) as update,
        ):
            for _ in range(2):
                algo.training_step()
        assert update.call_count == 2 * num_iters
        assert update_target_network.call_count == expected_updates * num_nets
    finally:
        algo.stop()


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main(["-v", __file__]))
