from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from rllib.connectors.common.numpy_to_tensor import NumpyToTensor
from rllib.connectors.connector_v2 import ConnectorV2
from rllib.core.columns import Columns
from rllib.core.rl_module.apis.value_function_api import ValueFunctionAPI
from rllib.evaluation.postprocessing import Postprocessing
from rllib.utils.annotations import override
from rllib.utils.numpy import convert_to_numpy
from rllib.utils.postprocessing.value_predictions import compute_value_targets
from rllib.utils.postprocessing.zero_padding import (
    split_and_zero_pad_n_episodes,
    unpad_data_if_necessary,
)

if TYPE_CHECKING:
    import gymnasium as gym

    from rllib.algorithms.algorithm_config import AlgorithmConfig
    from rllib.core.rl_module.multi_rl_module import MultiRLModule
    from rllib.utils.typing import EpisodeType


class GeneralAdvantageEstimation(ConnectorV2):
    """Learner ConnectorV2 piece computing GAE advantages and value targets on episodes.

    This ConnectorV2:
    - Operates on a list of Episode objects (single- or multi-agent).
    - Should be used only in the Learner pipeline and as one of the last pieces (due
    to the fact that it requires the batch for the value functions to be already
    complete).
    - Requires the incoming episodes to already be elongated by one artificial timestep
    at the end  (last obs, actions, states, etc.. repeated, last reward=0.0, etc..),
    making it possible to combine the per-timestep value computations with the
    necessary "bootstrap" value computations at the episode (chunk) truncation points.
    The extra timestep should be added using the `rllib.connectors.learner.
    add_one_ts_to_episodes_and_truncate.AddOneTsToEpisodesAndTruncate` connector piece.

    The GAE computation is performed in an efficient way through using the arriving
    `batch` as forward batch for the value function, extracting the bootstrap values
    (at the artificially added time steos) and all other value predictions (all other
    timesteps), performing GAE, and adding the results back into `batch` (under
    Postprocessing.ADVANTAGES and Postprocessing.VALUE_TARGETS.
    """

    def __init__(
        self,
        input_observation_space: gym.Space | None = None,
        input_action_space: gym.Space | None = None,
        *,
        gamma: float,
        lambda_: float,
        config: AlgorithmConfig | None = None,
    ):
        """Initializes a GeneralAdvantageEstimation instance.

        Args:
            input_observation_space: The (optional) input observation space for this
                connector piece. This is the space coming from a previous connector
                piece in the (env-to-module or learner) pipeline or is directly
                defined within the gym.Env.
            input_action_space: The (optional) input action space for this connector
                piece. This is the space coming from a previous connector piece in the
                (module-to-env) pipeline or is directly defined within the gym.Env.
            gamma: The discount factor gamma.
            lambda_: The lambda parameter for General Advantage Estimation (GAE).
                Defines the exponential weight used between actually measured rewards
                vs value function estimates over multiple time steps. Specifically,
                `lambda_` balances short-term, low-variance estimates with longer-term,
                high-variance returns. A `lambda_` or 0.0 makes the GAE rely only on
                immediate rewards (and vf predictions from there on, reducing variance,
                but increasing bias), while a `lambda_` of 1.0 only incorporates vf
                predictions at the truncation points of the given episodes or episode
                chunks (reducing bias but increasing variance).
            config: The (optional) AlgorithmConfig to look up module-specific `gamma`
                and `lambda_` values in (see
                `AlgorithmConfig.multi_agent(algorithm_config_overrides_per_module)`).
                Modules without such overrides use the given `gamma` and `lambda_`.
        """
        super().__init__(input_observation_space, input_action_space)
        self.gamma = gamma
        self.lambda_ = lambda_
        self.config = config

        # Internal numpy-to-tensor connector to translate GAE results (advantages and
        # vf targets) into tensors.
        self._numpy_to_tensor_connector = None

    @override(ConnectorV2)
    def __call__(
        self,
        *,
        rl_module: MultiRLModule,
        episodes: list[EpisodeType],
        batch: dict[str, Any],
        **kwargs,
    ):
        # Device to place all GAE result tensors (advantages and value targets) on.
        device = None

        # Extract all single-agent episodes.
        sa_episodes_list = list(
            self.single_agent_episode_iterator(episodes, agents_that_stepped_only=False)
        )
        # Perform the value nets' forward passes.
        # TODO (sven): We need to check here in the pipeline already, whether a module
        #  should even be updated or not (which we usually do after(!) the Learner
        #  pipeline). This is an open TODO to move this filter into a connector as well.
        #  For now, we'll just check, whether `mid` is in batch and skip if it isn't.
        vf_preds = rl_module.foreach_module(
            func=lambda mid, module: (
                module.compute_values(batch[mid])
                if mid in batch and isinstance(module, ValueFunctionAPI)
                else None
            ),
            return_dict=True,
        )
        # Loop through all modules and perform each one's GAE computation.
        for module_id, module_vf_preds in vf_preds.items():
            # Skip those outputs of RLModules that are not implementers of
            # `ValueFunctionAPI`.
            if module_vf_preds is None:
                continue

            module = rl_module[module_id]
            device = module_vf_preds.device
            # Convert to numpy for the upcoming GAE computations.
            module_vf_preds = convert_to_numpy(module_vf_preds)

            # Collect (single-agent) episode lengths for this particular module.
            episode_lens = [
                len(e) for e in sa_episodes_list if e.module_id in [None, module_id]
            ]

            # Remove all zero-padding again, if applicable, for the upcoming
            # GAE computations.
            module_vf_preds = unpad_data_if_necessary(episode_lens, module_vf_preds)
            # Look up module-specific `gamma` and `lambda_` overrides, if any.
            gamma, lambda_ = self.gamma, self.lambda_
            if (
                self.config is not None
                and module_id in self.config.algorithm_config_overrides_per_module
            ):
                module_config = self.config.get_config_for_module(module_id)
                gamma, lambda_ = module_config.gamma, module_config.lambda_
            # Compute value targets.
            module_value_targets = compute_value_targets(
                values=module_vf_preds,
                rewards=unpad_data_if_necessary(
                    episode_lens,
                    convert_to_numpy(batch[module_id][Columns.REWARDS]),
                ),
                terminateds=unpad_data_if_necessary(
                    episode_lens,
                    convert_to_numpy(batch[module_id][Columns.TERMINATEDS]),
                ),
                truncateds=unpad_data_if_necessary(
                    episode_lens,
                    convert_to_numpy(batch[module_id][Columns.TRUNCATEDS]),
                ),
                gamma=gamma,
                lambda_=lambda_,
            )
            assert module_value_targets.shape[0] == sum(episode_lens)

            module_advantages = module_value_targets - module_vf_preds
            # Drop vf-preds, not needed in loss. Note that in the DefaultPPORLModule,
            # vf-preds are recomputed with each `forward_train` call anyway to compute
            # the vf loss.
            # Standardize advantages (used for more stable and better weighted
            # policy gradient computations). Compute the statistics only over those
            # timesteps that count toward the loss. The extra bootstrap timestep at the
            # end of each episode (see `AddOneTsToEpisodesAndTruncate`) is masked out
            # and its "advantage" is meaningless (roughly -V(s)), so including it would
            # skew both mean and std.
            valid_advantages = module_advantages
            if Columns.LOSS_MASK in batch[module_id]:
                loss_mask = unpad_data_if_necessary(
                    episode_lens,
                    convert_to_numpy(batch[module_id][Columns.LOSS_MASK]),
                ).astype(bool)
                if loss_mask.any():
                    valid_advantages = module_advantages[loss_mask]
            module_advantages = (module_advantages - valid_advantages.mean()) / max(
                1e-4, valid_advantages.std()
            )

            # Zero-pad the new computations, if necessary.
            if module.is_stateful():
                module_advantages = np.stack(
                    split_and_zero_pad_n_episodes(
                        module_advantages,
                        episode_lens=episode_lens,
                        max_seq_len=module.model_config["max_seq_len"],
                    ),
                    axis=0,
                )
                module_value_targets = np.stack(
                    split_and_zero_pad_n_episodes(
                        module_value_targets,
                        episode_lens=episode_lens,
                        max_seq_len=module.model_config["max_seq_len"],
                    ),
                    axis=0,
                )
            batch[module_id][Postprocessing.ADVANTAGES] = module_advantages
            batch[module_id][Postprocessing.VALUE_TARGETS] = module_value_targets

        # Convert all GAE results to tensors.
        if self._numpy_to_tensor_connector is None:
            self._numpy_to_tensor_connector = NumpyToTensor(
                as_learner_connector=True, device=device
            )
        tensor_results = self._numpy_to_tensor_connector(
            rl_module=rl_module,
            batch={
                mid: {
                    Postprocessing.ADVANTAGES: module_batch[Postprocessing.ADVANTAGES],
                    Postprocessing.VALUE_TARGETS: (
                        module_batch[Postprocessing.VALUE_TARGETS]
                    ),
                }
                for mid, module_batch in batch.items()
                if vf_preds[mid] is not None
            },
            episodes=episodes,
        )
        # Move converted tensors back to `batch`.
        for mid, module_batch in tensor_results.items():
            batch[mid].update(module_batch)

        return batch
