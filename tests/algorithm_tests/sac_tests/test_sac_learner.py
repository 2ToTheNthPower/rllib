import gymnasium as gym
import numpy as np
import pytest

from rllib.algorithms.sac import SACConfig
from rllib.core import DEFAULT_MODULE_ID
from rllib.core.columns import Columns
from rllib.utils.framework import try_import_torch

torch, _ = try_import_torch()

OBS_SPACE = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)
BOX = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)


def _build_learner(action_space, **training_kwargs):
    config = (
        SACConfig()
        .environment(observation_space=OBS_SPACE, action_space=action_space)
        .training(**training_kwargs)
    )
    spaces = {DEFAULT_MODULE_ID: (OBS_SPACE, action_space)}
    return config.build_learner(spaces=spaces)


@pytest.mark.parametrize(
    "action_space, target_entropy, expected",
    [
        (gym.spaces.Discrete(2), "auto", 0.98 * np.log(2)),
        (gym.spaces.Discrete(5), "auto", 0.98 * np.log(5)),
        (gym.spaces.Discrete(5), 0.3, 0.3),
        (BOX, "auto", -2.0),
    ],
)
def test_target_entropy(action_space, target_entropy, expected):
    learner = _build_learner(action_space, target_entropy=target_entropy)
    np.testing.assert_allclose(
        float(learner.target_entropy[DEFAULT_MODULE_ID]), expected, rtol=1e-5
    )


@pytest.mark.parametrize("logit, alpha_increases", [(0.0, False), (10.0, True)])
def test_discrete_alpha_moves_toward_target_entropy(logit, alpha_increases):
    """Alpha must grow for a near-deterministic policy and shrink for a uniform one."""
    learner = _build_learner(gym.spaces.Discrete(3))
    module = learner.module[DEFAULT_MODULE_ID]
    # Make the policy's action distribution independent of the observation.
    weight, bias = list(module.pi.parameters())[-2:]
    with torch.no_grad():
        weight.zero_()
        bias.copy_(torch.tensor([logit, 0.0, 0.0]))

    batch_size = 8
    batch = {
        Columns.OBS: torch.randn(batch_size, 4),
        Columns.NEXT_OBS: torch.randn(batch_size, 4),
        Columns.ACTIONS: torch.zeros(batch_size, dtype=torch.long),
        Columns.REWARDS: torch.ones(batch_size),
        Columns.TERMINATEDS: torch.zeros(batch_size),
        Columns.TRUNCATEDS: torch.zeros(batch_size),
        "weights": torch.ones(batch_size),
        "n_step": torch.ones(batch_size),
    }
    loss = learner.compute_loss_for_module(
        module_id=DEFAULT_MODULE_ID,
        config=learner.config,
        batch=batch,
        fwd_out=module.forward_train(batch),
    )
    loss.backward()
    # Gradient descent increases alpha, if the gradient is negative.
    grad = learner.curr_log_alpha[DEFAULT_MODULE_ID].grad
    assert (grad.item() < 0.0) == alpha_increases


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main(["-v", __file__]))
