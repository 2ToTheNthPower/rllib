# Backward compat import.
from rllib.algorithms.appo.default_appo_rl_module import (  # noqa
    DefaultAPPORLModule as APPORLModule,
)
from ray._common.deprecation import deprecation_warning

deprecation_warning(
    old="rllib.algorithms.appo.appo_rl_module.APPORLModule",
    new="rllib.algorithms.appo.default_appo_rl_module.DefaultAPPORLModule",
    error=False,
)
