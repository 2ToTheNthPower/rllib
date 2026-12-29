"""Tests that GAE uses the `gamma` and `lambda_` overrides of individual modules."""

import gymnasium as gym
import numpy as np
import pytest

from rllib.algorithms.marwil import MARWILConfig
from rllib.algorithms.ppo import PPOConfig
from rllib.connectors.learner import GeneralAdvantageEstimation
from rllib.core.columns import Columns
from rllib.core.rl_module.multi_rl_module import MultiRLModuleSpec
from rllib.core.rl_module.rl_module import RLModuleSpec
from rllib.env.single_agent_episode import SingleAgentEpisode
from rllib.evaluation.postprocessing import Postprocessing
from rllib.utils.framework import try_import_torch

torch, _ = try_import_torch()

OBS_SPACE = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)
ACT_SPACE = gym.spaces.Discrete(2)
GAMMA = 0.9
LAMBDA = 0.8


def _reference(rewards, values, gamma, lambda_):
    """Computes the value targets of one truncated episode, step by step."""
    targets, advantage = [], 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        advantage = delta + gamma * lambda_ * advantage
        targets.append(advantage + values[t])
    return np.array(targets[::-1])


@pytest.mark.parametrize("config_cls", [PPOConfig, MARWILConfig])
def test_gae_uses_module_specific_gamma_and_lambda(config_cls):
    expected = {
        "default": (GAMMA, LAMBDA),
        "gamma_only": (0.5, LAMBDA),
        "lambda_only": (GAMMA, 0.0),
        "other_override": (GAMMA, LAMBDA),
    }
    config = (
        config_cls()
        .environment(observation_space=OBS_SPACE, action_space=ACT_SPACE)
        .training(gamma=GAMMA)
        .multi_agent(
            policies=set(expected),
            policy_mapping_fn=lambda aid, *a, **kw: aid,
            algorithm_config_overrides_per_module={
                "gamma_only": config_cls.overrides(gamma=0.5),
                "lambda_only": config_cls.overrides(lambda_=0.0),
                "other_override": config_cls.overrides(lr=0.1),
            },
        )
        .rl_module(
            rl_module_spec=MultiRLModuleSpec(
                rl_module_specs={
                    mid: RLModuleSpec(
                        observation_space=OBS_SPACE, action_space=ACT_SPACE
                    )
                    for mid in expected
                }
            )
        )
        .debugging(seed=0)
    )
    config.lambda_ = LAMBDA
    learner = config.build_learner()
    (gae,) = [
        c
        for c in learner._learner_connector.connectors
        if isinstance(c, GeneralAdvantageEstimation)
    ]

    # One truncated episode with 5 steps plus the bootstrap step per module.
    rng = np.random.default_rng(0)
    episodes, batch, rewards = [], {}, {}
    for mid in expected:
        obs = rng.uniform(-1, 1, (7, 4)).astype(np.float32)
        rewards[mid] = np.append(rng.normal(size=5), 0.0).astype(np.float32)
        episode = SingleAgentEpisode(
            observations=list(obs),
            actions=[0] * 6,
            rewards=list(rewards[mid]),
            truncated=True,
            len_lookback_buffer=0,
        )
        episode.module_id = mid
        episodes.append(episode)
        batch[mid] = {
            Columns.OBS: torch.from_numpy(obs[:6]),
            Columns.REWARDS: torch.from_numpy(rewards[mid]),
            Columns.TERMINATEDS: torch.zeros(6, dtype=torch.bool),
            Columns.TRUNCATEDS: torch.tensor([False] * 4 + [True, False]),
            Columns.LOSS_MASK: torch.tensor([True] * 5 + [False]),
        }
    values = {
        mid: learner.module[mid].compute_values(batch[mid]).detach().numpy()
        for mid in expected
    }

    out = gae(rl_module=learner.module, episodes=episodes, batch=batch)

    for mid, (gamma, lambda_) in expected.items():
        np.testing.assert_allclose(
            out[mid][Postprocessing.VALUE_TARGETS][:5].numpy(),
            _reference(rewards[mid][:5], values[mid], gamma, lambda_),
            atol=1e-5,
            err_msg=mid,
        )
