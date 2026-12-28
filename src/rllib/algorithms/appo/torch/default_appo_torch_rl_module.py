from ray.util.annotations import DeveloperAPI

from rllib.algorithms.appo.default_appo_rl_module import DefaultAPPORLModule
from rllib.algorithms.ppo.torch.default_ppo_torch_rl_module import (
    DefaultPPOTorchRLModule,
)


@DeveloperAPI
class DefaultAPPOTorchRLModule(DefaultPPOTorchRLModule, DefaultAPPORLModule):
    pass
