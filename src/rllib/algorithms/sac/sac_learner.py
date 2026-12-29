from __future__ import annotations

from typing import TYPE_CHECKING

import gymnasium as gym
import numpy as np

from rllib.algorithms.dqn.dqn_learner import DQNLearner
from rllib.core.learner.learner import Learner
from rllib.utils.annotations import override
from rllib.utils.lambda_defaultdict import LambdaDefaultDict

if TYPE_CHECKING:
    from rllib.core.rl_module.multi_rl_module import MultiRLModuleSpec
    from rllib.utils.typing import ModuleID, TensorType

# Now, this is double defined: In `DefaultSACRLModule` and here. I would keep it here
# or push it into the `Learner` as these are recurring keys in RL.
LOGPS_KEY = "logps"
QF_LOSS_KEY = "qf_loss"
QF_MEAN_KEY = "qf_mean"
QF_MAX_KEY = "qf_max"
QF_MIN_KEY = "qf_min"
QF_PREDS = "qf_preds"
QF_TWIN_LOSS_KEY = "qf_twin_loss"
QF_TWIN_PREDS = "qf_twin_preds"
TD_ERROR_MEAN_KEY = "td_error_mean"
CRITIC_TARGET = "critic_target"
ACTION_DIST_INPUTS_NEXT = "action_dist_inputs_next"
QF_TARGET_NEXT = "q_target_next"
ACTION_PROBS_NEXT = "action_probs_next"
ACTION_LOG_PROBS_NEXT = "action_log_probs_next"
ACTION_PROBS = "action_probs"
ACTION_LOG_PROBS = "action_log_probs"


class SACLearner(DQNLearner):
    @override(Learner)
    def build(self) -> None:
        # Store the current alpha in log form. We need it during optimization
        # in log form.
        self.curr_log_alpha: dict[ModuleID, TensorType] = LambdaDefaultDict(
            lambda module_id: self._get_tensor_variable(
                # Note, we want to train the temperature parameter.
                [
                    np.log(
                        self.config.get_config_for_module(module_id).initial_alpha
                    ).astype(np.float32)
                ],
                trainable=True,
            )
        )

        # We need to call the `super()`'s `build()` method here to have the variables
        # for the alpha already defined.
        super().build()

        self.target_entropy: dict[ModuleID, TensorType] = LambdaDefaultDict(
            lambda module_id: self._get_tensor_variable(
                self._get_target_entropy(module_id)
            )
        )

    @override(Learner)
    def remove_module(self, module_id: ModuleID, **kwargs) -> MultiRLModuleSpec:
        """Removes the temperature and target entropy.

        Note, this means that we also need to remove the corresponding
        temperature optimizer.
        """
        marl_spec = super().remove_module(module_id, **kwargs)
        # Alpha is not part of the RLModule, so `super` doesn't unregister it.
        log_alpha = self.curr_log_alpha.pop(module_id, None)
        if log_alpha is not None:
            self._params.pop(self.get_param_ref(log_alpha), None)
        self.target_entropy.pop(module_id, None)

        return marl_spec

    @override(Learner)
    def add_module(
        self,
        *,
        module_id,
        module_spec,
        config_overrides=None,
        new_should_module_be_updated=None,
    ):
        # First call `super`'s `add_module` method. This also creates the new module's
        # log alpha (see `self.curr_log_alpha`) and registers it with its optimizer. Do
        # not replace that variable here, otherwise it would never be trained.
        marl_spec = super().add_module(
            module_id=module_id,
            module_spec=module_spec,
            config_overrides=config_overrides,
            new_should_module_be_updated=new_should_module_be_updated,
        )
        # Add also the target entropy for the new module.
        self.target_entropy[module_id] = self._get_tensor_variable(
            self._get_target_entropy(module_id)
        )
        return marl_spec

    def _get_target_entropy(self, module_id: ModuleID) -> TensorType:
        """Returns the target entropy to use for the loss.

        Args:
            module_id: Module ID for which the target entropy should be
                returned.

        Returns:
            Target entropy.
        """
        target_entropy = self.config.get_config_for_module(module_id).target_entropy
        if target_entropy is None or target_entropy == "auto":
            action_space = self._module_spec.module_specs[module_id].action_space
            # The entropy of a discrete policy is in [0, log(n)]. Aim for slightly less
            # than that of the uniform policy (https://arxiv.org/abs/1910.07207).
            if isinstance(action_space, gym.spaces.Discrete):
                target_entropy = 0.98 * np.log(action_space.n)
            # The differential entropy of a continuous policy may be negative.
            else:
                target_entropy = -np.prod(action_space.shape)
        return target_entropy
