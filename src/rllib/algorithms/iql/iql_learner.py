from __future__ import annotations

from typing import TYPE_CHECKING

from rllib.algorithms.dqn.dqn_learner import DQNLearner
from rllib.utils.annotations import (
    OverrideToImplementCustomLogic_CallToSuperRecommended,
    override,
)
from rllib.utils.lambda_defaultdict import LambdaDefaultDict

if TYPE_CHECKING:
    from rllib.core.rl_module.multi_rl_module import MultiRLModuleSpec
    from rllib.utils.typing import ModuleID, TensorType

QF_TARGET_PREDS = "qf_target_preds"
VF_PREDS_NEXT = "vf_preds_next"
VF_LOSS = "value_loss"


class IQLLearner(DQNLearner):
    @OverrideToImplementCustomLogic_CallToSuperRecommended
    @override(DQNLearner)
    def build(self) -> None:
        # Build the `DQNLearner` (builds the target network).
        super().build()

        # Define the expectile parameter(s).
        self.expectile: dict[ModuleID, TensorType] = LambdaDefaultDict(
            lambda module_id: self._get_tensor_variable(
                # Note, we want to train with a certain expectile.
                [self.config.get_config_for_module(module_id).expectile],
                trainable=False,
            )
        )

        # Define the temperature for the actor advantage loss.
        self.temperature: dict[ModuleID, TensorType] = LambdaDefaultDict(
            lambda module_id: self._get_tensor_variable(
                # Note, we want to train with a certain expectile.
                [self.config.get_config_for_module(module_id).beta],
                trainable=False,
            )
        )

        # Store loss tensors here temporarily inside the loss function for (exact)
        # consumption later by the compute gradients function.
        # Keys=(module_id, optimizer_name), values=loss tensors (in-graph).
        self._temp_losses = {}

    @override(DQNLearner)
    def remove_module(self, module_id: ModuleID, **kwargs) -> MultiRLModuleSpec:
        """Removes the expectile and temperature for removed modules."""
        # First call `super`'s `remove_module` method.
        marl_spec = super().remove_module(module_id, **kwargs)
        # Remove the expectile from the mapping.
        self.expectile.pop(module_id, None)
        # Remove the temperature from the mapping.
        self.temperature.pop(module_id, None)

        return marl_spec

    @override(DQNLearner)
    def add_module(
        self,
        *,
        module_id,
        module_spec,
        config_overrides=None,
        new_should_module_be_updated=None,
    ):
        """Adds the expectile and temperature for new modules."""
        # First call `super`'s `add_module` method.
        marl_spec = super().add_module(
            module_id=module_id,
            module_spec=module_spec,
            config_overrides=config_overrides,
            new_should_module_be_updated=new_should_module_be_updated,
        )
        # Add the expectile to the mapping.
        self.expectile[module_id] = self._get_tensor_variable(
            # Note, we want to train with a certain expectile.
            [self.config.get_config_for_module(module_id).expectile],
            trainable=False,
        )
        # Add the temperature to the mapping.
        self.temperature[module_id] = self._get_tensor_variable(
            # Note, we want to train with a certain expectile.
            [self.config.get_config_for_module(module_id).beta],
            trainable=False,
        )
        return marl_spec
