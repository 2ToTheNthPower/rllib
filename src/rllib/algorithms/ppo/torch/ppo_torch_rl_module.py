# Backward compat import.
from ray._common.deprecation import deprecation_warning

from rllib.algorithms.ppo.torch.default_ppo_torch_rl_module import (
    DefaultPPOTorchRLModule as PPOTorchRLModule,  # noqa: F401, TC001
)

deprecation_warning(
    old="rllib.algorithms.ppo.torch.ppo_torch_rl_module.PPOTorchRLModule",
    new="rllib.algorithms.ppo.torch.default_ppo_torch_rl_module."
    "DefaultPPOTorchRLModule",
    error=False,
)
