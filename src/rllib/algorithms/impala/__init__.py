from rllib.algorithms.impala.impala import (
    IMPALA,
    Impala,
    IMPALAConfig,
    ImpalaConfig,
)
from rllib.algorithms.impala.impala_tf_policy import (
    ImpalaTF1Policy,
    ImpalaTF2Policy,
)
from rllib.algorithms.impala.impala_torch_policy import ImpalaTorchPolicy

__all__ = [
    "IMPALA",
    "IMPALAConfig",
    "Impala",
    # Deprecated names (lowercase)
    "ImpalaConfig",
    # @OldAPIStack
    "ImpalaTF1Policy",
    "ImpalaTF2Policy",
    "ImpalaTorchPolicy",
]
