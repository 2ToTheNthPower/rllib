from rllib.env.external.rllink import RLlink  # noqa
from ray._common.deprecation import deprecation_warning

deprecation_warning(
    old="rllib.env.utils.external_env_protocol",
    new="rllib.env.external.rllink",
    error=False,
)
