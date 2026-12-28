# Backward compat import.
from rllib.algorithms.ppo.torch.default_ppo_torch_rl_module import (  # noqa
    DefaultPPOTorchRLModule as PPOTorchRLModule,
)
from ray._common.deprecation import deprecation_warning


deprecation_warning(
    old="rllib.algorithms.ppo.torch.ppo_torch_rl_module.PPOTorchRLModule",
    new="rllib.algorithms.ppo.torch.default_ppo_torch_rl_module."
    "DefaultPPOTorchRLModule",
    error=False,
)
