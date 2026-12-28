# Backward compat import.
from ray._common.deprecation import deprecation_warning

deprecation_warning(
    old="rllib.algorithms.ppo.ppo_rl_module.PPORLModule",
    new="rllib.algorithms.ppo.default_ppo_rl_module.DefaultPPORLModule",
    error=False,
)
