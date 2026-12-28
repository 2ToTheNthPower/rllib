from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Any

from ray.util.annotations import DeveloperAPI

from rllib.algorithms.ppo.default_ppo_rl_module import DefaultPPORLModule
from rllib.core.learner.utils import make_target_network
from rllib.core.models.base import ACTOR, ENCODER_OUT
from rllib.core.rl_module.apis import (
    TARGET_NETWORK_ACTION_DIST_INPUTS,
    TargetNetworkAPI,
)
from rllib.utils.annotations import (
    OverrideToImplementCustomLogic_CallToSuperRecommended,
    override,
)

if TYPE_CHECKING:
    from rllib.utils.typing import NetworkType


@DeveloperAPI
class DefaultAPPORLModule(DefaultPPORLModule, TargetNetworkAPI, abc.ABC):
    """Default RLModule used by APPO, if user does not specify a custom RLModule.

    Users who want to train their RLModules with APPO may implement any RLModule
    (or TorchRLModule) subclass as long as the custom class also implements the
    `ValueFunctionAPI` (see rllib.core.rl_module.apis.value_function_api.py)
    and the `TargetNetworkAPI` (see
    rllib.core.rl_module.apis.target_network_api.py).
    """

    @override(TargetNetworkAPI)
    def make_target_networks(self):
        self._old_encoder = make_target_network(self.encoder)
        self._old_pi = make_target_network(self.pi)

    @override(TargetNetworkAPI)
    def get_target_network_pairs(self) -> list[tuple[NetworkType, NetworkType]]:
        return [
            (self.encoder, self._old_encoder),
            (self.pi, self._old_pi),
        ]

    @override(TargetNetworkAPI)
    def forward_target(self, batch: dict[str, Any]) -> dict[str, Any]:
        old_pi_inputs_encoded = self._old_encoder(batch)[ENCODER_OUT][ACTOR]
        old_action_dist_logits = self._old_pi(old_pi_inputs_encoded)
        return {TARGET_NETWORK_ACTION_DIST_INPUTS: old_action_dist_logits}

    @OverrideToImplementCustomLogic_CallToSuperRecommended
    @override(DefaultPPORLModule)
    def get_non_inference_attributes(self) -> list[str]:
        # Get the NON inference-only attributes from the parent class.
        ret = super().get_non_inference_attributes()
        # Add the two (APPO) target networks to it (NOT needed in
        # inference-only mode).
        ret += ["_old_encoder", "_old_pi"]
        return ret
