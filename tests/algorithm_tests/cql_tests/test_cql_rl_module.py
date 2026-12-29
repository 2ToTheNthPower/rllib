import gymnasium as gym
import numpy as np
import pytest

from rllib.algorithms.cql import CQLConfig
from rllib.core import DEFAULT_MODULE_ID
from rllib.core.columns import Columns
from rllib.utils.framework import try_import_torch

torch, _ = try_import_torch()

OBS_SPACE = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)
ACTION_SPACE = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
BATCH_SIZE = 6
NUM_ACTIONS = 5


@pytest.mark.parametrize("twin_q", [True, False])
def test_penalty_q_values_are_computed_at_current_obs(twin_q):
    """All actions in the CQL penalty, also those from pi(s'), must use Q(s, .)."""
    config = (
        CQLConfig()
        .environment(observation_space=OBS_SPACE, action_space=ACTION_SPACE)
        .training(num_actions=NUM_ACTIONS, twin_q=twin_q)
    )
    learner = config.build_learner(
        spaces={DEFAULT_MODULE_ID: (OBS_SPACE, ACTION_SPACE)}
    )
    module = learner.module[DEFAULT_MODULE_ID].unwrapped()

    obs = torch.rand(BATCH_SIZE, 4)
    next_obs = torch.rand(BATCH_SIZE, 4)
    fwd_out = module.forward_train(
        {
            Columns.OBS: obs,
            Columns.NEXT_OBS: next_obs,
            Columns.ACTIONS: torch.rand(BATCH_SIZE, 2),
        }
    )

    obs_repeat = obs.repeat_interleave(NUM_ACTIONS, dim=0)
    next_obs_repeat = next_obs.repeat_interleave(NUM_ACTIONS, dim=0)

    q_nets = {"q": (module.qf_encoder, module.qf)}
    if twin_q:
        q_nets["q_twin"] = (module.qf_twin_encoder, module.qf_twin)
    for name, (encoder, head) in q_nets.items():
        for source in ["rand", "curr", "next"]:
            expected = module._qf_forward_train_helper(
                {
                    Columns.OBS: obs_repeat,
                    Columns.ACTIONS: fwd_out[f"actions_{source}_repeat"],
                },
                encoder,
                head,
            )
            torch.testing.assert_close(
                fwd_out[f"{name}_{source}_repeat"].flatten(),
                expected.flatten(),
                msg=lambda m, k=f"{name}_{source}": f"{k}: {m}",
            )

    # The next actions must still be sampled from (and scored by) pi(.|s').
    logits = module.pi(module.pi_encoder({Columns.OBS: next_obs_repeat})["encoder_out"])
    dist = module.get_train_action_dist_cls().from_logits(logits)
    torch.testing.assert_close(
        fwd_out["logps_next_repeat"].flatten(),
        dist.logp(fwd_out["actions_next_repeat"]).flatten(),
        atol=1e-3,
        rtol=1e-3,
    )


def test_random_actions_have_same_range_as_policy_actions():
    """Policy and Q-net use normalized actions, independent of the env's bounds."""
    action_space = gym.spaces.Box(
        np.array([-2.0, 0.0], np.float32), np.array([2.0, 10.0], np.float32)
    )
    config = CQLConfig().environment(
        observation_space=OBS_SPACE, action_space=action_space
    )
    learner = config.build_learner(
        spaces={DEFAULT_MODULE_ID: (OBS_SPACE, action_space)}
    )
    module = learner.module[DEFAULT_MODULE_ID].unwrapped()
    fwd_out = module.forward_train(
        {
            Columns.OBS: torch.rand(256, 4),
            Columns.NEXT_OBS: torch.rand(256, 4),
            Columns.ACTIONS: torch.rand(256, 2),
        }
    )
    actions = fwd_out["actions_rand_repeat"]
    expected = torch.ones(2)
    torch.testing.assert_close(actions.amax(0), expected, atol=0.05, rtol=0.0)
    torch.testing.assert_close(actions.amin(0), -expected, atol=0.05, rtol=0.0)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main(["-v", __file__]))
