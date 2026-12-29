import gymnasium as gym
import numpy as np
import pytest

from rllib.algorithms.cql import CQLConfig
from rllib.algorithms.cql.cql_torch_policy import CQLTorchPolicy
from rllib.policy.sample_batch import SampleBatch

OBS_SPACE = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)
ACTION_SPACE = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
BATCH_SIZE = 8


def _build_policy(**training_kwargs):
    config = (
        CQLConfig()
        .api_stack(
            enable_rl_module_and_learner=False,
            enable_env_runner_and_connector_v2=False,
        )
        .framework("torch")
        .training(
            train_batch_size=BATCH_SIZE, bc_iters=0, num_actions=2, **training_kwargs
        )
    )
    return CQLTorchPolicy(OBS_SPACE, ACTION_SPACE, config.to_dict())


def _batch():
    rng = np.random.default_rng(0)

    def uniform(*shape):
        return rng.uniform(-0.9, 0.9, shape).astype(np.float32)

    return SampleBatch(
        {
            SampleBatch.OBS: uniform(BATCH_SIZE, 4),
            SampleBatch.NEXT_OBS: uniform(BATCH_SIZE, 4),
            SampleBatch.ACTIONS: uniform(BATCH_SIZE, 2),
            SampleBatch.REWARDS: uniform(BATCH_SIZE),
            SampleBatch.TERMINATEDS: np.zeros(BATCH_SIZE, bool),
            SampleBatch.TRUNCATEDS: np.zeros(BATCH_SIZE, bool),
            "weights": np.ones(BATCH_SIZE, np.float32),
        }
    )


@pytest.mark.parametrize("twin_q", [True, False])
@pytest.mark.parametrize("thresh, increases", [(-1000.0, True), (1000.0, False)])
def test_lagrangian_updates_critics_and_alpha_prime(twin_q, thresh, increases):
    """Alpha prime must grow iff the conservative gap exceeds the threshold."""
    policy = _build_policy(twin_q=twin_q, lagrangian=True, lagrangian_thresh=thresh)
    critic_params = [
        p
        for optim in policy.critic_optims
        for g in optim.param_groups
        for p in g["params"]
    ]
    old_critic = [p.detach().clone() for p in critic_params]

    for _ in range(2):
        policy.learn_on_batch(_batch())

    log_alpha_prime = policy.model.log_alpha_prime.item()
    assert log_alpha_prime != 0.0
    assert (log_alpha_prime > 0.0) == increases
    assert any(
        (p != old).any() for p, old in zip(critic_params, old_critic, strict=True)
    )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main(["-v", __file__]))
