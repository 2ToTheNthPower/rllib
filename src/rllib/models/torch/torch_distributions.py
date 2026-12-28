from ray._common.deprecation import deprecation_warning

from rllib.core.distribution.torch.torch_distribution import (  # noqa
    TorchCategorical,
    TorchDeterministic,
    TorchDiagGaussian,
    TorchDistribution,
    TorchMultiCategorical,
    TorchMultiDistribution,
    TorchSquashedGaussian,
)

deprecation_warning(
    old="rllib.models.torch.torch_distributions.TorchDistribution",
    new="rllib.core.distribution.torch.torch_distribution.TorchDistribution",
    error=False,
)
