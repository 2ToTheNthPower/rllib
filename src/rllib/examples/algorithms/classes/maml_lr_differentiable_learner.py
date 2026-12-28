from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rllib.core.learner.torch.torch_differentiable_learner import (
    TorchDifferentiableLearner,
)
from rllib.utils.annotations import override
from rllib.utils.framework import try_import_torch

if TYPE_CHECKING:
    from rllib.algorithms.algorithm_config import AlgorithmConfig
    from rllib.utils.typing import ModuleID, TensorType

torch, nn = try_import_torch()


class MAMLTorchDifferentiableLearner(TorchDifferentiableLearner):
    """A `TorchDifferentiableLearner` to perform MAML learning.

    This `TorchDifferentiableLearner`
    - defines a funcitonal MSE loss for learning simple (here non-linear)
    prediction.
    """

    @override(TorchDifferentiableLearner)
    def compute_loss_for_module(
        self,
        *,
        module_id: ModuleID,
        config: AlgorithmConfig,
        batch: dict[str, Any],
        fwd_out: dict[str, TensorType],
    ) -> TensorType:
        """Defines a simple MSE prediction loss for continuous task."""
        return nn.functional.mse_loss(fwd_out["y_pred"], batch["y"])
