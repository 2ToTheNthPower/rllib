from ray._common.deprecation import deprecation_warning

deprecation_warning(
    old="rllib.models.torch.torch_distributions.TorchDistribution",
    new="rllib.core.distribution.torch.torch_distribution.TorchDistribution",
    error=False,
)
