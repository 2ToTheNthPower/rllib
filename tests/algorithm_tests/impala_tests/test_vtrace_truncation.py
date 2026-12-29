"""Truncated trajectories must bootstrap from V; only terminated ones must not."""

from unittest import mock

import gymnasium as gym
import numpy as np
import pytest

from rllib.algorithms.appo import APPOConfig
from rllib.algorithms.appo.torch import appo_torch_learner
from rllib.algorithms.impala import IMPALAConfig
from rllib.algorithms.impala.torch import impala_torch_learner
from rllib.algorithms.impala.torch.vtrace_torch_v2 import vtrace_torch
from rllib.core import DEFAULT_MODULE_ID
from rllib.core.columns import Columns
from rllib.core.rl_module.default_model_config import DefaultModelConfig
from rllib.env.single_agent_episode import SingleAgentEpisode
from rllib.utils.framework import try_import_torch

torch, _ = try_import_torch()

# With r=1.0 and gamma=0.9, V=10.0 is the exact value of a never-ending episode.
GAMMA = 0.9
VALUE = 10.0


@pytest.mark.parametrize(
    "terminated, expected_vs, expected_advantages",
    [
        (False, [10.0, 10.0, 10.0], [0.0, 0.0, 0.0]),
        (True, [2.71, 1.9, 1.0], [-7.29, -8.1, -9.0]),
    ],
)
def test_vtrace_loss_mask(terminated, expected_vs, expected_advantages):
    # 3 real timesteps plus the appended (masked) bootstrap timestep.
    loss_mask = torch.tensor([[1.0], [1.0], [1.0], [0.0]])
    terminateds = torch.tensor([[0.0], [0.0], [float(terminated)], [0.0]])
    logp = torch.zeros(4, 1)
    vs, advantages = vtrace_torch(
        target_action_log_probs=logp,
        behaviour_action_log_probs=logp,
        discounts=GAMMA * (1.0 - terminateds) * loss_mask,
        rewards=loss_mask.clone(),
        values=torch.full((4, 1), VALUE),
        # Belongs to a different trajectory, must not have any effect.
        bootstrap_values=torch.tensor([1000.0]),
        loss_mask=loss_mask,
    )
    np.testing.assert_allclose(vs[:3, 0], expected_vs, rtol=1e-5)
    np.testing.assert_allclose(advantages[:3, 0], expected_advantages, atol=1e-5)


@pytest.mark.parametrize("use_lstm", [False, True])
@pytest.mark.parametrize(
    "config_cls, learner_file",
    [(IMPALAConfig, impala_torch_learner), (APPOConfig, appo_torch_learner)],
)
def test_learner_bootstraps_truncated_episodes(config_cls, learner_file, use_lstm):
    obs_space = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)
    act_space = gym.spaces.Discrete(2)
    config = (
        config_cls()
        .environment(observation_space=obs_space, action_space=act_space)
        .env_runners(rollout_fragment_length=10)
        .training(gamma=GAMMA)
        .rl_module(model_config=DefaultModelConfig(use_lstm=use_lstm, max_seq_len=6))
    )
    learner = config.build_learner()
    module = learner.module[DEFAULT_MODULE_ID]
    compute_values = module.compute_values
    module.compute_values = lambda *args, **kwargs: torch.full_like(
        compute_values(*args, **kwargs), VALUE
    )

    # Different lengths, such that episodes end in the middle of a batch row.
    episodes = []
    for len_ in [10, 3, 7, 10]:
        extra_model_outputs = {
            Columns.ACTION_LOGP: [np.log(0.5)] * len_,
            Columns.ACTION_DIST_INPUTS: [np.zeros(2, np.float32)] * len_,
        }
        if use_lstm:
            state = {
                k: np.asarray(v, np.float32)
                for k, v in module.get_initial_state().items()
            }
            extra_model_outputs[Columns.STATE_OUT] = [state] * len_
        episodes.append(
            SingleAgentEpisode(
                observation_space=obs_space,
                action_space=act_space,
                observations=[obs_space.sample() for _ in range(len_ + 1)],
                actions=[0] * len_,
                rewards=[1.0] * len_,
                truncated=True,
                len_lookback_buffer=0,
                extra_model_outputs=extra_model_outputs,
            )
        )
    batch = learner._learner_connector(
        rl_module=learner.module, batch={}, episodes=episodes, shared_data={}
    )[DEFAULT_MODULE_ID]

    outputs = {}

    def spy(**kwargs):
        outputs["vs"], outputs["advantages"] = vtrace_torch(**kwargs)
        # No terminated episodes: The discount is only 0.0 at masked timesteps.
        outputs["valid"] = kwargs["discounts"] > 0.0
        return outputs["vs"], outputs["advantages"]

    with mock.patch.object(learner_file, "vtrace_torch", spy):
        learner.compute_loss_for_module(
            module_id=DEFAULT_MODULE_ID,
            config=config,
            batch=batch,
            fwd_out=module.forward_train(batch),
        )

    valid = outputs["valid"]
    assert valid.sum() == 10 + 3 + 7 + 10
    np.testing.assert_allclose(outputs["vs"][valid], VALUE, rtol=1e-5)
    np.testing.assert_allclose(outputs["advantages"][valid], 0.0, atol=1e-4)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main(["-v", __file__]))
