from types import SimpleNamespace
from unittest import mock

import pytest

from rllib.algorithms.dreamerv3.torch.dreamerv3_torch_learner import (
    DreamerV3TorchLearner,
)
from rllib.utils.framework import try_import_torch

torch, nn = try_import_torch()


@pytest.mark.parametrize(
    "return_range, expected_scale",
    # Small returns must not be scaled up, large ones must be scaled down.
    [(0.0, 1.0), (0.01, 1.0), (1.0, 1.0), (50.0, 50.0)],
)
def test_advantages_are_scaled_by_max_of_1_and_return_range(
    return_range, expected_scale
):
    actor = SimpleNamespace(
        ema_value_target_pct5=nn.Parameter(torch.tensor(float("nan"))),
        ema_value_target_pct95=nn.Parameter(torch.tensor(float("nan"))),
    )
    learner = mock.MagicMock()
    learner.module.__getitem__.return_value.unwrapped.return_value.actor = actor

    # The 5th and 95th percentile are exactly `return_range` apart.
    targets = torch.linspace(0.0, return_range / 0.9, 101).unsqueeze(-1)
    predictions = targets - 0.001

    advantages = DreamerV3TorchLearner._compute_scaled_value_targets(
        learner,
        module_id="default_policy",
        config=SimpleNamespace(return_normalization_decay=0.99),
        value_targets_t0_to_Hm1_BxT=targets,
        value_predictions_t0_to_Hm1_BxT=predictions,
    )

    torch.testing.assert_close(
        advantages,
        torch.full_like(advantages, 0.001 / expected_scale),
        rtol=1e-2,
        atol=1e-6,
    )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main(["-v", __file__]))
