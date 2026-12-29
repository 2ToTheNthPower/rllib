# Backward compat import.
from ray._common.deprecation import deprecation_warning

from rllib.algorithms.appo.torch.default_appo_torch_rl_module import (
    DefaultAPPOTorchRLModule as APPOTorchRLModule,  # noqa: F401
)

deprecation_warning(
    old="rllib.algorithms.appo.torch.appo_torch_rl_module.APPOTorchRLModule",
    new="rllib.algorithms.appo.torch.default_appo_torch_rl_module."
    "DefaultAPPOTorchRLModule",
    error=False,
)
