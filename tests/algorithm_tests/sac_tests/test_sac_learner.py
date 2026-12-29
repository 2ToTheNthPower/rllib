import gymnasium as gym
import numpy as np
import pytest

from rllib.algorithms.sac import SACConfig
from rllib.core import DEFAULT_MODULE_ID
from rllib.core.columns import Columns
from rllib.core.rl_module.rl_module import RLModuleSpec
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


def _compute_loss(learner, module_id, batch_size=8):
    module = learner.module[module_id]
    if isinstance(module.action_space, gym.spaces.Discrete):
        actions = torch.zeros(batch_size, dtype=torch.long)
    else:
        actions = torch.zeros(batch_size, *module.action_space.shape)
    batch = {
        Columns.OBS: torch.randn(batch_size, 4),
        Columns.NEXT_OBS: torch.randn(batch_size, 4),
        Columns.ACTIONS: actions,
        Columns.REWARDS: torch.ones(batch_size),
        Columns.TERMINATEDS: torch.zeros(batch_size),
        Columns.TRUNCATEDS: torch.zeros(batch_size),
        "weights": torch.ones(batch_size),
        "n_step": torch.ones(batch_size),
    }
    return learner.compute_loss_for_module(
        module_id=module_id,
        config=learner.config.get_config_for_module(module_id),
        batch=batch,
        fwd_out=module.forward_train(batch),
    )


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

    _compute_loss(learner, DEFAULT_MODULE_ID).backward()
    # Gradient descent increases alpha, if the gradient is negative.
    grad = learner.curr_log_alpha[DEFAULT_MODULE_ID].grad
    assert (grad.item() < 0.0) == alpha_increases


@pytest.mark.parametrize("action_space", [BOX, gym.spaces.Discrete(3)])
def test_alpha_of_added_module_is_trained(action_space):
    learner = _build_learner(action_space)
    module_spec = RLModuleSpec.from_module(learner.module[DEFAULT_MODULE_ID])
    marl_spec = learner.add_module(
        module_id="new_module",
        module_spec=module_spec,
        config_overrides=SACConfig.overrides(initial_alpha=0.5),
    )
    module_ids = [DEFAULT_MODULE_ID, "new_module"]
    old = {mid: learner.curr_log_alpha[mid].item() for mid in module_ids}
    np.testing.assert_allclose(old["new_module"], np.log(0.5), rtol=1e-5)

    losses = {mid: _compute_loss(learner, mid) for mid in module_ids}
    gradients = learner.compute_gradients(losses)
    learner.apply_gradients(learner.postprocess_gradients(gradients))
    for mid in module_ids:
        assert learner.curr_log_alpha[mid].item() != old[mid], mid
    assert "new_module" in marl_spec.module_specs


@pytest.mark.parametrize("action_space", [BOX, gym.spaces.Discrete(3)])
@pytest.mark.parametrize("twin_q", [True, False])
def test_update_with_and_without_twin_q(action_space, twin_q):
    learner = _build_learner(action_space, twin_q=twin_q)
    module = learner.module[DEFAULT_MODULE_ID]
    old = {k: v.detach().clone() for k, v in module.named_parameters()}

    losses = {DEFAULT_MODULE_ID: _compute_loss(learner, DEFAULT_MODULE_ID)}
    gradients = learner.compute_gradients(losses)
    learner.apply_gradients(learner.postprocess_gradients(gradients))

    new = dict(module.named_parameters())
    for net in ["pi.", "qf."] + (["qf_twin."] if twin_q else []):
        keys = [k for k in old if k.startswith(net)]
        assert keys, net
        assert any(not torch.equal(old[k], new[k]) for k in keys), net


def test_discrete_loss_is_finite_for_deterministic_policy():
    """Action probs that underflow to 0.0 must not produce NaN losses/gradients."""
    learner = _build_learner(gym.spaces.Discrete(3))
    module = learner.module[DEFAULT_MODULE_ID]
    weight, bias = list(module.pi.parameters())[-2:]
    with torch.no_grad():
        weight.zero_()
        bias.copy_(torch.tensor([200.0, 0.0, 0.0]))

    loss = _compute_loss(learner, DEFAULT_MODULE_ID)
    assert torch.isfinite(loss)
    loss.backward()
    for name, param in module.named_parameters():
        assert param.grad is None or torch.isfinite(param.grad).all(), name


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main(["-v", __file__]))
