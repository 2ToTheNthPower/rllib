import dataclasses

import numpy as np
import pytest
from gymnasium.spaces import Box, Dict, Discrete

from rllib.algorithms.dqn.dqn_catalog import DQNCatalog
from rllib.algorithms.dqn.torch.default_dqn_torch_rl_module import (
    DefaultDQNTorchRLModule,
)
from rllib.core.columns import Columns
from rllib.core.models.base import ENCODER_OUT
from rllib.core.rl_module.default_model_config import DefaultModelConfig
from rllib.utils import tree
from rllib.utils.framework import try_import_torch
from rllib.utils.torch_utils import FLOAT_MIN, convert_to_torch_tensor

torch, nn = try_import_torch()


# Custom encoder, config and catalog to test Dict observation spaces.
# RLlib does not build encoders for Dict observation spaces out of the box so we define our own.
class DictFlattenEncoder(nn.Module):
    def __init__(self, obs_space, output_dim=64):
        super().__init__()
        total_dim = sum(
            int(np.prod(space.shape)) for space in obs_space.spaces.values()
        )
        self.net = nn.Sequential(
            nn.Linear(total_dim, output_dim),
            nn.ReLU(),
        )

    def forward(self, inputs):
        obs = inputs[Columns.OBS]
        flat_obs = torch.cat(
            [obs[k].reshape(obs[k].shape[0], -1) for k in sorted(obs.keys())],
            dim=-1,
        )
        return {ENCODER_OUT: self.net(flat_obs)}


class DictEncoderConfig:
    def __init__(self, obs_space, output_dim=64):
        self.obs_space = obs_space
        self.output_dims = (output_dim,)

    def build(self, framework):
        return DictFlattenEncoder(self.obs_space, output_dim=self.output_dims[0])


class DictObsDQNCatalog(DQNCatalog):
    @classmethod
    def _get_encoder_config(
        cls, observation_space, model_config_dict, action_space=None
    ):
        return DictEncoderConfig(observation_space, output_dim=64)


# Observation space definitions.
OBS_SPACES = {
    "box": Box(low=-1.0, high=1.0, shape=(8,), dtype=np.float32),
    "image": Box(low=0, high=255, shape=(64, 64, 3), dtype=np.uint8),
    "dict": Dict(
        {
            "sensors": Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32),
            "position": Box(low=-10.0, high=10.0, shape=(3,), dtype=np.float32),
            "mode": Discrete(4),
        }
    ),
}


def _get_dqn_module(observation_space, action_space, **config_overrides):
    model_config = dataclasses.asdict(DefaultModelConfig())
    model_config.update(
        {
            "double_q": True,
            "dueling": True,
            "epsilon": [(0, 1.0), (10000, 0.05)],
            "num_atoms": 1,
            "v_min": -10.0,
            "v_max": 10.0,
        }
    )
    model_config.update(config_overrides)

    # Use custom catalog for Dict observation spaces.
    catalog_class = (
        DictObsDQNCatalog if isinstance(observation_space, Dict) else DQNCatalog
    )

    module = DefaultDQNTorchRLModule(
        observation_space=observation_space,
        action_space=action_space,
        model_config=model_config,
        catalog_class=catalog_class,
        inference_only=False,
    )

    # Create target networks (normally done by the learner).
    module.make_target_networks()
    return module


class TestDQNRLModule:
    @pytest.mark.parametrize("obs_space_name", ["box", "image", "dict"])
    @pytest.mark.parametrize("forward_method", ["train", "exploration", "inference"])
    @pytest.mark.parametrize("double_q", [True, False])
    @pytest.mark.parametrize("dueling", [True, False])
    def test_forward(self, obs_space_name, forward_method, double_q, dueling):
        """Test forward methods with different obs spaces and config settings."""
        obs_space = OBS_SPACES[obs_space_name]
        action_space = Discrete(4)

        module = _get_dqn_module(
            obs_space, action_space, double_q=double_q, dueling=dueling
        )

        if (
            forward_method == "train"
        ):  # forward train needs batching, exploration and inference don't
            module.train()
            # Create a batch first
            batch_size = 4
            obs_list = [obs_space.sample() for _ in range(batch_size)]
            next_obs_list = [obs_space.sample() for _ in range(batch_size)]

            obs_batch = tree.map_structure(
                lambda *x: np.stack(x, axis=0, dtype=np.float32), *obs_list
            )
            next_obs_batch = tree.map_structure(
                lambda *x: np.stack(x, axis=0, dtype=np.float32), *next_obs_list
            )

            batch = {
                Columns.OBS: convert_to_torch_tensor(obs_batch),
                Columns.NEXT_OBS: convert_to_torch_tensor(next_obs_batch),
                Columns.ACTIONS: convert_to_torch_tensor(
                    np.array([0] * batch_size, dtype=np.int64)
                ),
                Columns.REWARDS: convert_to_torch_tensor(
                    np.array([1.0] * batch_size, dtype=np.float32)
                ),
                Columns.TERMINATEDS: convert_to_torch_tensor(
                    np.array([False] * batch_size, dtype=np.bool_)
                ),
                Columns.TRUNCATEDS: convert_to_torch_tensor(
                    np.array([False] * batch_size, dtype=np.bool_)
                ),
            }

            # Forward pass and check outputs
            output = module.forward_train(batch)

            assert "qf_preds" in output
            assert output["qf_preds"].shape == (4, action_space.n)

            if double_q:
                assert "qf_next_preds" in output
                assert output["qf_next_preds"].shape == (4, action_space.n)
            else:
                assert "qf_next_preds" not in output
        else:
            module.eval()
            # Create a single observation batch
            obs = obs_space.sample()
            if isinstance(obs_space, Dict):
                obs_tensor = tree.map_structure(
                    lambda x: convert_to_torch_tensor(x.astype(np.float32)[None]),
                    obs,
                )
            else:
                obs_tensor = convert_to_torch_tensor(obs.astype(np.float32)[None])
            batch = {Columns.OBS: obs_tensor}

            # Forward pass and check outputs
            if forward_method == "exploration":
                output = module.forward_exploration(batch, t=0)
            else:
                output = module.forward_inference(batch)

            assert Columns.ACTIONS in output
            assert output[Columns.ACTIONS].shape == (1,)

    @pytest.mark.parametrize("use_lstm", [False, True])
    def test_dueling_distributional_value_stream(self, use_lstm):
        """The value stream must contribute to the Q-value distribution."""
        num_actions, num_atoms = 3, 5
        module = _get_dqn_module(
            OBS_SPACES["box"],
            Discrete(num_actions),
            num_atoms=num_atoms,
            use_lstm=use_lstm,
        )
        if use_lstm:
            batch = {
                Columns.OBS: torch.randn(2, 4, 8),
                Columns.STATE_IN: {
                    k: torch.zeros(2, *v.shape)
                    for k, v in module.get_initial_state().items()
                },
            }
            leading_dims = (2, 4)
        else:
            batch = {Columns.OBS: torch.randn(8, 8)}
            leading_dims = (8,)

        output = module.compute_q_values(batch)
        assert output["qf_preds"].shape == (*leading_dims, num_actions)
        assert output["qf_logits"].shape == (*leading_dims, num_actions, num_atoms)
        # Advantages are centered over the actions, leaving only the value stream.
        values = module.vf(module.encoder(batch)[ENCODER_OUT])
        torch.testing.assert_close(output["qf_logits"].mean(dim=-2), values)

        # The value stream must be trainable.
        output["qf_preds"].square().sum().backward()
        assert max(p.grad.abs().max() for p in module.vf.parameters()) > 0.01

    @pytest.mark.parametrize("epsilon", [0.0, 0.5, 1.0])
    @pytest.mark.parametrize("batch_size, time_dim", [(1, 1), (3, 1), (3, 4)])
    def test_exploration_with_lstm(self, epsilon, batch_size, time_dim):
        """Stateful modules must return one action per batch item and timestep."""
        module = _get_dqn_module(
            OBS_SPACES["box"], Discrete(4), use_lstm=True, epsilon=epsilon
        )
        batch = {
            Columns.OBS: torch.randn(batch_size, time_dim, 8),
            Columns.STATE_IN: {
                k: torch.zeros(batch_size, *v.shape)
                for k, v in module.get_initial_state().items()
            },
        }
        actions = module.forward_exploration(batch, t=0)[Columns.ACTIONS]
        assert actions.shape == (batch_size, time_dim)
        if epsilon == 0.0:
            greedy_actions = module.compute_q_values(batch)["qf_preds"].argmax(dim=-1)
            torch.testing.assert_close(actions, greedy_actions)

    @pytest.mark.parametrize(
        "q_values, explored",
        [
            ([0.0, 0.0, 0.0], {0, 1, 2}),
            ([0.0, 1.0, -1.0], {0, 1, 2}),
            ([0.0, 1.0, float("-inf")], {0, 1}),
            ([0.0, 1.0, FLOAT_MIN], {0, 1}),
        ],
    )
    def test_exploration_samples_all_unmasked_actions(self, q_values, explored):
        """Only masked actions (-inf or FLOAT_MIN) are excluded from exploration."""
        module = _get_dqn_module(OBS_SPACES["box"], Discrete(3), epsilon=1.0)
        q_values = torch.tensor(q_values).repeat(256, 1)
        module.compute_q_values = lambda batch: {"qf_preds": q_values}
        actions = module.forward_exploration({}, t=0)[Columns.ACTIONS]
        assert set(actions.tolist()) == explored

    def test_exploration_randomness_uses_q_value_device(self):
        """Test epsilon-greedy sampling on a non-CPU module device."""
        obs_space = OBS_SPACES["box"]
        # Place the module on a non-CPU device. The "meta" device is used as a
        # stand-in for CUDA to keep this test runnable without a GPU.
        module = _get_dqn_module(obs_space, Discrete(4)).to("meta")
        module.eval()
        obs = convert_to_torch_tensor(
            obs_space.sample().astype(np.float32)[None], device="meta"
        )

        # The random mask must be created on the same device as the Q-values,
        # otherwise `torch.where` raises a device mismatch error. Note that the
        # epsilon schedule itself intentionally stays on the CPU.
        output = module.forward_exploration({Columns.OBS: obs}, t=0)

        assert output[Columns.ACTIONS].device == obs.device


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main(["-v", __file__]))
