from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any

from ray.util.annotations import PublicAPI

from rllib.connectors.connector_v2 import ConnectorV2
from rllib.env.multi_agent_episode import MultiAgentEpisode
from rllib.utils.annotations import override

if TYPE_CHECKING:
    from rllib.core.rl_module.rl_module import RLModule
    from rllib.utils.typing import EpisodeType


@PublicAPI(stability="alpha")
class ModuleToAgentUnmapping(ConnectorV2):
    """Performs flipping of `data` from ModuleID- to AgentID based mapping.

    Before mapping:
    data[module1] -> [col, e.g. ACTIONS]
    -> [dict mapping episode-identifying tuples to lists of data]
    data[module2] -> ...

    After mapping:
    data[ACTIONS]: [dict mapping episode-identifying tuples to lists of data]

    Note that episode-identifying tuples have the form of: (episode_id,) in the
    single-agent case and (ma_episode_id, agent_id, module_id) in the multi-agent
    case.
    """

    @override(ConnectorV2)
    def __call__(
        self,
        *,
        rl_module: RLModule,
        batch: dict[str, Any],
        episodes: list[EpisodeType],
        explore: bool | None = None,
        shared_data: dict | None = None,
        **kwargs,
    ) -> Any:
        # This Connector should only be used in a multi-agent setting.
        assert isinstance(episodes[0], MultiAgentEpisode)

        agent_data = defaultdict(dict)
        for module_data in batch.values():
            for column, values_dict in module_data.items():
                agent_data[column].update(values_dict)

        return dict(agent_data)
