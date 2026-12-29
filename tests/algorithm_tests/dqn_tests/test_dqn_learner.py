import math
from unittest import mock

import gymnasium as gym
import numpy as np
import pytest

from rllib.algorithms.dqn import DQNConfig
from rllib.algorithms.dqn.dqn_learner import QF_PROBS
from rllib.core import DEFAULT_MODULE_ID
from rllib.core.columns import Columns
from rllib.utils.framework import try_import_torch

torch, _ = try_import_torch()

NUM_ATOMS = 5


@pytest.mark.parametrize(
    "probs, expected_entropy",
    [
        ([1 / NUM_ATOMS] * NUM_ATOMS, math.log(NUM_ATOMS)),
        ([0.5, 0.5, 0.0, 0.0, 0.0], math.log(2)),
        ([1.0, 0.0, 0.0, 0.0, 0.0], 0.0),
    ],
)
def test_logged_action_dist_entropy(probs, expected_entropy):
    """The metric must be the (non-negative) entropy, also if some probs are 0."""
    obs_space = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)
    action_space = gym.spaces.Discrete(2)
    config = (
        DQNConfig()
        .environment(observation_space=obs_space, action_space=action_space)
        .training(num_atoms=NUM_ATOMS, v_min=-1.0, v_max=1.0)
    )
    learner = config.build_learner(
        spaces={DEFAULT_MODULE_ID: (obs_space, action_space)}
    )
    batch_size = 8
    batch = {
        Columns.OBS: torch.rand(batch_size, 4),
        Columns.NEXT_OBS: torch.rand(batch_size, 4),
        Columns.ACTIONS: torch.zeros(batch_size, dtype=torch.int64),
        Columns.REWARDS: torch.rand(batch_size),
        Columns.TERMINATEDS: torch.zeros(batch_size, dtype=torch.bool),
        Columns.TRUNCATEDS: torch.zeros(batch_size, dtype=torch.bool),
        "weights": torch.ones(batch_size),
        "n_step": torch.ones(batch_size),
    }
    fwd_out = learner.module[DEFAULT_MODULE_ID].forward_train(batch)
    fwd_out[QF_PROBS] = torch.tensor(probs).expand_as(fwd_out[QF_PROBS])

    with mock.patch.object(learner.metrics, "log_dict") as log_dict:
        learner.compute_loss_for_module(
            module_id=DEFAULT_MODULE_ID,
            config=config,
            batch=batch,
            fwd_out=fwd_out,
        )

    logged = {k: v for call in log_dict.call_args_list for k, v in call.args[0].items()}
    assert logged["action_dist_mean_entropy"].item() == pytest.approx(
        expected_entropy, abs=1e-5
    )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main(["-v", __file__]))
