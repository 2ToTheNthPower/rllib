from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from rllib.core.columns import Columns
from rllib.core.learner.torch.torch_learner import TorchLearner
from rllib.core.testing.testing_learner import BaseTestingLearner

if TYPE_CHECKING:
    from rllib.algorithms.algorithm_config import AlgorithmConfig
    from rllib.utils.typing import ModuleID, TensorType


class BCTorchLearner(TorchLearner, BaseTestingLearner):
    def compute_loss_for_module(
        self,
        *,
        module_id: ModuleID,
        config: AlgorithmConfig,
        batch: dict[str, Any],
        fwd_out: dict[str, TensorType],
    ) -> TensorType:
        BaseTestingLearner.compute_loss_for_module(
            self,
            module_id=module_id,
            config=config,
            batch=batch,
            fwd_out=fwd_out,
        )
        action_dist_inputs = fwd_out[Columns.ACTION_DIST_INPUTS]
        action_dist_class = self._module[module_id].get_train_action_dist_cls()
        action_dist = action_dist_class.from_logits(action_dist_inputs)
        loss = -torch.mean(action_dist.logp(batch[Columns.ACTIONS]))

        return loss
