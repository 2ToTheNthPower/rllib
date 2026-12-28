from ray._common.deprecation import Deprecated

from rllib.offline.estimators.weighted_importance_sampling import (
    WeightedImportanceSampling,
)


@Deprecated(
    new="rllib.offline.estimators.weighted_importance_sampling::"
    "WeightedImportanceSampling",
    error=True,
)
class WeightedImportanceSamplingEstimator(WeightedImportanceSampling):
    pass
