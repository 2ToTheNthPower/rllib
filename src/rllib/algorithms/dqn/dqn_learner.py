from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any

from rllib.connectors.common.add_observations_from_episodes_to_batch import (
    AddObservationsFromEpisodesToBatch,
)
from rllib.connectors.learner.add_next_observations_from_episodes_to_train_batch import (
    AddNextObservationsFromEpisodesToTrainBatch,
)
from rllib.core.learner.learner import Learner
from rllib.core.learner.utils import update_target_network
from rllib.core.rl_module.apis import QNetAPI, TargetNetworkAPI
from rllib.utils.annotations import (
    OverrideToImplementCustomLogic_CallToSuperRecommended,
    override,
)
from rllib.utils.metrics import (
    LAST_TARGET_UPDATE_TS,
    NUM_ENV_STEPS_SAMPLED_LIFETIME,
    NUM_TARGET_UPDATES,
)

if TYPE_CHECKING:
    from rllib.core.rl_module.multi_rl_module import MultiRLModuleSpec
    from rllib.core.rl_module.rl_module import RLModuleSpec
    from rllib.policy.sample_batch import MultiAgentBatch
    from rllib.utils.typing import ModuleID, ShouldModuleBeUpdatedFn

# Now, this is double defined: In `SACRLModule` and here. I would keep it here
# or push it into the `Learner` as these are recurring keys in RL.
ATOMS = "atoms"
QF_LOSS_KEY = "qf_loss"
QF_LOGITS = "qf_logits"
QF_MEAN_KEY = "qf_mean"
QF_MAX_KEY = "qf_max"
QF_MIN_KEY = "qf_min"
QF_NEXT_PREDS = "qf_next_preds"
QF_TARGET_NEXT_PREDS = "qf_target_next_preds"
QF_TARGET_NEXT_PROBS = "qf_target_next_probs"
QF_PREDS = "qf_preds"
QF_PROBS = "qf_probs"
TD_ERROR_MEAN_KEY = "td_error_mean"


class DQNLearner(Learner):
    @OverrideToImplementCustomLogic_CallToSuperRecommended
    @override(Learner)
    def build(self) -> None:
        super().build()

        self.last_update_ts_by_mid = defaultdict(int)  # Returns 0 for missing keys
        # Timesteps trained on so far, if training from a data iterator.
        self._num_timesteps_from_iterator = 0

        # Make target networks.
        self.module.foreach_module(
            lambda mid, mod: (
                mod.make_target_networks()
                if isinstance(mod, TargetNetworkAPI)
                else None
            )
        )

        # Prepend the "add-NEXT_OBS-from-episodes-to-train-batch" connector piece (right
        # after the corresponding "add-OBS-..." default piece).
        self._learner_connector.insert_after(
            AddObservationsFromEpisodesToBatch,
            AddNextObservationsFromEpisodesToTrainBatch(),
        )

    @override(Learner)
    def add_module(
        self,
        *,
        module_id: ModuleID,
        module_spec: RLModuleSpec,
        config_overrides: dict | None = None,
        new_should_module_be_updated: ShouldModuleBeUpdatedFn | None = None,
    ) -> MultiRLModuleSpec:
        marl_spec = super().add_module(
            module_id=module_id,
            module_spec=module_spec,
            config_overrides=config_overrides,
            new_should_module_be_updated=new_should_module_be_updated,
        )
        # Create target networks for added Module, if applicable.
        if isinstance(self.module[module_id].unwrapped(), TargetNetworkAPI):
            self.module[module_id].unwrapped().make_target_networks()
        return marl_spec

    @override(Learner)
    def after_minibatch_update(
        self, *, minibatch: MultiAgentBatch, timesteps: dict[str, Any]
    ) -> None:
        """Updates the target Q Networks."""
        super().after_minibatch_update(minibatch=minibatch, timesteps=timesteps)

        if self.iterator:
            # One `update()` call may pull many batches from the data iterator, but
            # `timesteps` is fixed throughout the call. Count the timesteps here.
            self._num_timesteps_from_iterator += minibatch.env_steps() * max(
                1, self.config.num_learners
            )
            timestep = self._num_timesteps_from_iterator
        else:
            timestep = timesteps.get(NUM_ENV_STEPS_SAMPLED_LIFETIME, 0)

        for module_id, module in self.module._rl_modules.items():
            config = self.config.get_config_for_module(module_id)
            if timestep - self.last_update_ts_by_mid[
                module_id
            ] >= config.target_network_update_freq and isinstance(
                module.unwrapped(), TargetNetworkAPI
            ):
                for (
                    main_net,
                    target_net,
                ) in module.unwrapped().get_target_network_pairs():
                    update_target_network(
                        main_net=main_net,
                        target_net=target_net,
                        tau=config.tau,
                    )
                # Increase lifetime target network update counter by one.
                self.metrics.log_value(
                    (module_id, NUM_TARGET_UPDATES), 1, reduce="lifetime_sum"
                )
                # Update the (single-value -> window=1) last updated timestep metric.
                self.last_update_ts_by_mid[module_id] = timestep
                self.metrics.log_value(
                    (module_id, LAST_TARGET_UPDATE_TS), timestep, reduce="max"
                )

    @classmethod
    @override(Learner)
    def rl_module_required_apis(cls) -> list[type]:
        # In order for a PPOLearner to update an RLModule, it must implement the
        # following APIs:
        return [QNetAPI, TargetNetworkAPI]
