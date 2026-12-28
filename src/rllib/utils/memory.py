from ray._common.deprecation import deprecation_warning

deprecation_warning(
    old="rllib.utils.memory.[...]",
    new="rllib.utils.numpy.[...]",
    error=True,
)
