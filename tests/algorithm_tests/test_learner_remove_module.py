"""Modules must be removable through the LearnerGroup for every algorithm."""

import gymnasium as gym
import numpy as np
import pytest

from rllib.algorithms.appo import APPOConfig
from rllib.algorithms.bc import BCConfig
from rllib.algorithms.cql import CQLConfig
from rllib.algorithms.dqn import DQNConfig
from rllib.algorithms.impala import IMPALAConfig
from rllib.algorithms.iql import IQLConfig
from rllib.algorithms.marwil import MARWILConfig
from rllib.algorithms.ppo import PPOConfig
from rllib.algorithms.sac import SACConfig
from rllib.algorithms.tqc import TQCConfig
from rllib.core import DEFAULT_MODULE_ID
from rllib.core.rl_module.rl_module import RLModuleSpec

OBS_SPACE = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)
BOX = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
DISCRETE = gym.spaces.Discrete(3)


@pytest.mark.parametrize(
    "config_class, action_space",
    [
        (APPOConfig, DISCRETE),
        (BCConfig, BOX),
        (CQLConfig, BOX),
        (DQNConfig, DISCRETE),
        (IMPALAConfig, DISCRETE),
        (IQLConfig, BOX),
        (MARWILConfig, BOX),
        (PPOConfig, BOX),
        (SACConfig, BOX),
        (SACConfig, DISCRETE),
        (TQCConfig, BOX),
    ],
)
def test_add_and_remove_module(config_class, action_space):
    config = (
        config_class()
        .environment(observation_space=OBS_SPACE, action_space=action_space)
        .learners(num_learners=0)
    )
    learner_group = config.build_learner_group(
        spaces={DEFAULT_MODULE_ID: (OBS_SPACE, action_space)}
    )
    learner = learner_group._learner
    try:
        params_before = set(learner._params)

        learner_group.add_module(
            module_id="new_module",
            module_spec=RLModuleSpec.from_module(learner.module[DEFAULT_MODULE_ID]),
        )
        assert set(learner._params) > params_before

        marl_spec = learner_group.remove_module("new_module")

        assert set(marl_spec.module_specs) == {DEFAULT_MODULE_ID}
        assert set(learner.module.keys()) == {DEFAULT_MODULE_ID}
        # No parameters of the removed module (e.g. SAC's alpha) are left behind.
        assert set(learner._params) == params_before
    finally:
        learner_group.shutdown()


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main(["-v", __file__]))
