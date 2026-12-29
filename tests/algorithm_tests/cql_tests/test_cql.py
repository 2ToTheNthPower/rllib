from pathlib import Path

import pytest
import ray

from rllib.algorithms.cql import CQLConfig
from rllib.core import DEFAULT_MODULE_ID
from rllib.core.learner.learner import POLICY_LOSS_KEY
from rllib.utils.framework import try_import_torch
from rllib.utils.metrics import LEARNER_RESULTS

torch, _ = try_import_torch()

DATA_PATH = (
    Path(__file__).parents[2] / "offline_rl_tests/data/pendulum/pendulum-v1_enormous"
)


@pytest.fixture(scope="module", autouse=True)
def ray_cluster():
    ray.init()
    yield
    ray.shutdown()


def _build_algo(num_iters=1, **training_kwargs):
    config = (
        CQLConfig()
        .environment("Pendulum-v1")
        .offline_data(
            input_=[DATA_PATH.as_posix()],
            dataset_num_iters_per_learner=num_iters,
        )
        .learners(num_learners=0)
        .training(
            train_batch_size_per_learner=64,
            lr=None,
            actor_lr=1e-4,
            critic_lr=1e-4,
            alpha_lr=1e-4,
            **training_kwargs,
        )
        .evaluation(evaluation_interval=None)
    )
    return config.build()


@pytest.mark.parametrize("num_iters", [1, 2])
def test_training_step_with_local_learner(num_iters):
    """CQL must train on single batches (1 iter) and data iterators (>1 iters)."""
    algo = _build_algo(num_iters)
    try:
        for _ in range(2):
            results = algo.train()
        assert "qf_loss" in results[LEARNER_RESULTS][DEFAULT_MODULE_ID]
    finally:
        algo.stop()


@pytest.mark.parametrize(
    "target_network_update_freq, expected_updates",
    # One training step samples 64 timesteps.
    [(0, 4), (64, 4), (128, 2), (100_000, 0)],
)
def test_target_network_update_freq(target_network_update_freq, expected_updates):
    algo = _build_algo(target_network_update_freq=target_network_update_freq)
    try:
        module = algo.learner_group._learner.module[DEFAULT_MODULE_ID].unwrapped()

        def target_weights():
            return [
                p.detach().clone()
                for _, target_net in module.get_target_network_pairs()
                for p in target_net.parameters()
            ]

        num_updates = 0
        for _ in range(4):
            before = target_weights()
            # Not `train()`, which runs an arbitrary number of training steps.
            algo.training_step()
            num_updates += any(
                not a.equal(b) for a, b in zip(before, target_weights(), strict=True)
            )
        assert num_updates == expected_updates
    finally:
        algo.stop()


@pytest.mark.parametrize("num_iters", [1, 2])
def test_behavior_cloning_ends_after_bc_iters(num_iters):
    """After `bc_iters` updates, the actor must be trained on the Q-function."""
    algo = _build_algo(num_iters, bc_iters=4)
    try:
        learner = algo.learner_group._learner

        # The actor loss only depends on `q_curr` after the behavior cloning phase.
        uses_q = []
        compute_loss = learner.compute_loss_for_module

        def compute_loss_and_check(*, fwd_out, **kwargs):
            loss = compute_loss(fwd_out=fwd_out, **kwargs)
            policy_loss = learner._temp_losses[DEFAULT_MODULE_ID, POLICY_LOSS_KEY]
            (grad,) = torch.autograd.grad(
                policy_loss, fwd_out["q_curr"], retain_graph=True, allow_unused=True
            )
            uses_q.append(grad is not None)
            return loss

        learner.compute_loss_for_module = compute_loss_and_check
        while len(uses_q) < 8:
            algo.training_step()

        assert uses_q[:8] == [False] * 3 + [True] * 5

        # Restored learners must not start over with behavior cloning.
        state = learner.get_state()
        uses_q.clear()
        learner._num_updates_by_mid.clear()
        learner.set_state(state)
        algo.training_step()
        assert all(uses_q)
    finally:
        algo.stop()


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main(["-v", __file__]))
