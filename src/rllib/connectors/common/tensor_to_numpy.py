from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ray.util.annotations import PublicAPI

from rllib.connectors.connector_v2 import ConnectorV2
from rllib.utils.annotations import override
from rllib.utils.numpy import convert_to_numpy

if TYPE_CHECKING:
    from rllib.core.rl_module.rl_module import RLModule
    from rllib.utils.typing import EpisodeType


@PublicAPI(stability="alpha")
class TensorToNumpy(ConnectorV2):
    """Converts (framework) tensors across the entire input data into numpy arrays."""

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
        return convert_to_numpy(batch)
