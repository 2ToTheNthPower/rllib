from ray._common.deprecation import deprecation_warning

from rllib.offline.estimators.off_policy_estimator import (  # noqa: F401
    OffPolicyEstimator,
)

deprecation_warning(
    old="rllib.offline.off_policy_estimator",
    new="rllib.offline.estimators.off_policy_estimator",
    error=True,
)
