import gymnasium as gym
import numpy as np
import pytest

from rllib.algorithms.iql import IQLConfig
from rllib.core import DEFAULT_MODULE_ID
from rllib.core.rl_module.rl_module import RLModuleSpec

OBS_SPACE = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)
ACTION_SPACE = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)


@pytest.mark.parametrize(
    "overrides, expectile, beta",
    [({}, 0.7, 3.0), ({"expectile": 0.9, "beta": 5.0}, 0.9, 5.0)],
)
def test_added_module_uses_its_configured_expectile_and_beta(
    overrides, expectile, beta
):
    config = (
        IQLConfig()
        .environment(observation_space=OBS_SPACE, action_space=ACTION_SPACE)
        .training(expectile=0.7, beta=3.0)
    )
    learner = config.build_learner(
        spaces={DEFAULT_MODULE_ID: (OBS_SPACE, ACTION_SPACE)}
    )
    marl_spec = learner.add_module(
        module_id="new_module",
        module_spec=RLModuleSpec.from_module(learner.module[DEFAULT_MODULE_ID]),
        config_overrides=IQLConfig.overrides(**overrides),
    )

    assert learner.expectile["new_module"].item() == pytest.approx(expectile)
    assert learner.temperature["new_module"].item() == pytest.approx(beta)
    # The default module is unaffected.
    assert learner.expectile[DEFAULT_MODULE_ID].item() == pytest.approx(0.7)
    assert "new_module" in marl_spec.module_specs


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main(["-v", __file__]))
