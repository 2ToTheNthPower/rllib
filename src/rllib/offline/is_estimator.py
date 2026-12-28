from ray._common.deprecation import Deprecated

from rllib.offline.estimators.importance_sampling import ImportanceSampling


@Deprecated(
    new="rllib.offline.estimators.importance_sampling::ImportanceSampling",
    error=True,
)
class ImportanceSamplingEstimator(ImportanceSampling):
    pass
