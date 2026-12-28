from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rllib.connectors.connector import (
    AgentConnector,
    ConnectorContext,
)
from rllib.connectors.registry import register_connector
from rllib.utils.annotations import OldAPIStack

if TYPE_CHECKING:
    from rllib.utils.typing import AgentConnectorDataType


@OldAPIStack
class EnvSamplingAgentConnector(AgentConnector):
    def __init__(self, ctx: ConnectorContext, sign=False, limit=None):
        super().__init__(ctx)
        self.observation_space = ctx.observation_space

    def transform(self, ac_data: AgentConnectorDataType) -> AgentConnectorDataType:
        # EnvSamplingAgentConnector is a no-op connector.
        return ac_data

    def to_state(self):
        return EnvSamplingAgentConnector.__name__, {}

    @staticmethod
    def from_state(ctx: ConnectorContext, params: Any):
        return EnvSamplingAgentConnector(ctx, **params)


register_connector(EnvSamplingAgentConnector.__name__, EnvSamplingAgentConnector)
