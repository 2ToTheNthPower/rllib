from ray._common.deprecation import deprecation_warning

deprecation_warning(
    old="rllib.models.distributions.Distribution",
    new="rllib.core.distribution.distribution.Distribution",
    error=False,
)
