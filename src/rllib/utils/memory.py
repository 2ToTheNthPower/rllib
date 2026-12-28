from ray._common.deprecation import deprecation_warning

from rllib.utils.numpy import aligned_array, concat_aligned  # noqa

deprecation_warning(
    old="rllib.utils.memory.[...]",
    new="rllib.utils.numpy.[...]",
    error=True,
)
