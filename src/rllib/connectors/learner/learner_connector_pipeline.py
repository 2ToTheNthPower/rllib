from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ray.util.annotations import PublicAPI

from rllib.connectors.connector_pipeline_v2 import ConnectorPipelineV2
from rllib.utils.annotations import override
from rllib.utils.metrics import (
    ALL_MODULES,
    LEARNER_CONNECTOR,
    LEARNER_CONNECTOR_SUM_EPISODES_LENGTH_IN,
    LEARNER_CONNECTOR_SUM_EPISODES_LENGTH_OUT,
)

if TYPE_CHECKING:
    from rllib.core.rl_module.rl_module import RLModule
    from rllib.utils.metrics.metrics_logger import MetricsLogger
    from rllib.utils.typing import EpisodeType


@PublicAPI(stability="alpha")
class LearnerConnectorPipeline(ConnectorPipelineV2):
    """The connector pipeline that builds a Learner's train batch from episodes.

    Runs its connector pieces in order. If a `MetricsLogger` is passed, it also
    logs the sum of the episode lengths before and after the pipeline runs, and
    times the pipeline under the Learner connector metrics keys.
    """

    @override(ConnectorPipelineV2)
    def __call__(
        self,
        *,
        rl_module: RLModule,
        batch: dict[str, Any] | None = None,
        episodes: list[EpisodeType],
        explore: bool = False,
        shared_data: dict | None = None,
        metrics: MetricsLogger | None = None,
        **kwargs,
    ):
        # Log the sum of lengths of all episodes incoming.
        if metrics:
            metrics.log_value(
                (ALL_MODULES, LEARNER_CONNECTOR_SUM_EPISODES_LENGTH_IN),
                sum(map(len, episodes)),
            )

        # Make sure user does not necessarily send initial input into this pipeline.
        # Might just be empty and to be populated from `episodes`.
        ret = super().__call__(
            rl_module=rl_module,
            batch=batch if batch is not None else {},
            episodes=episodes,
            shared_data=shared_data if shared_data is not None else {},
            explore=explore,
            metrics=metrics,
            metrics_prefix_key=(
                ALL_MODULES,
                LEARNER_CONNECTOR,
            ),
            **kwargs,
        )

        # Log the sum of lengths of all episodes outgoing.
        if metrics:
            metrics.log_value(
                (ALL_MODULES, LEARNER_CONNECTOR_SUM_EPISODES_LENGTH_OUT),
                sum(map(len, episodes)),
            )

        return ret
