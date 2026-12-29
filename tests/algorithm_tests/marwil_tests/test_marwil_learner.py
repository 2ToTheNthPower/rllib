import gymnasium as gym
import numpy as np
import pytest

from rllib.algorithms.bc import BCConfig
from rllib.algorithms.marwil import MARWILConfig
from rllib.core import DEFAULT_MODULE_ID
from rllib.core.columns import Columns
from rllib.evaluation.postprocessing import Postprocessing
from rllib.utils.framework import try_import_torch

torch, _ = try_import_torch()

OBS_SPACE = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)
ACT_SPACE = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)


@pytest.mark.parametrize("leading_dims", [(6,), (2, 3)])
@pytest.mark.parametrize("use_loss_mask", [False, True])
@pytest.mark.parametrize("config_cls", [BCConfig, MARWILConfig])
def test_bc_logstd_coeff(config_cls, use_loss_mask, leading_dims):
    """The log-std term must be averaged over action dims and valid timesteps."""
    coeff = 0.1
    log_std = torch.randn(*leading_dims, 2)
    action_dist_inputs = torch.cat([torch.zeros_like(log_std), log_std], dim=-1)
    action_dist_inputs.requires_grad_()

    mask = torch.ones(leading_dims, dtype=torch.bool)
    batch = {
        Columns.OBS: torch.randn(*leading_dims, 4),
        Columns.ACTIONS: torch.zeros(*leading_dims, 2),
        # Together with the zero value predictions below, all advantages are 0.0 and
        # hence all exponential advantage weights are 1.0.
        Postprocessing.VALUE_TARGETS: torch.zeros(leading_dims),
    }
    if use_loss_mask:
        mask.view(-1)[-2:] = False
        batch[Columns.LOSS_MASK] = mask

    def compute_loss(bc_logstd_coeff):
        config = (
            config_cls()
            .environment(observation_space=OBS_SPACE, action_space=ACT_SPACE)
            .training(bc_logstd_coeff=bc_logstd_coeff)
        )
        learner = config.build_learner()
        module = learner.module[DEFAULT_MODULE_ID]
        module.compute_values = lambda *args, **kwargs: torch.zeros(leading_dims)
        return learner.compute_loss_for_module(
            module_id=DEFAULT_MODULE_ID,
            config=config,
            batch=batch,
            fwd_out={Columns.ACTION_DIST_INPUTS: action_dist_inputs},
        )

    loss = compute_loss(coeff)
    expected = compute_loss(0.0) - coeff * log_std.mean(dim=-1)[mask].mean()
    torch.testing.assert_close(loss, expected)

    # Masked timesteps must not contribute.
    loss.backward()
    assert (action_dist_inputs.grad[~mask] == 0.0).all()
    assert (action_dist_inputs.grad[mask][:, 2:] != 0.0).all()


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main(["-v", __file__]))
