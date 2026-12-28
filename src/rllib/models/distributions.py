from ray._common.deprecation import deprecation_warning

from rllib.core.distribution.distribution import Distribution  # noqa

deprecation_warning(
    old="rllib.models.distributions.Distribution",
    new="rllib.core.distribution.distribution.Distribution",
    error=False,
)
