from ray._common.deprecation import deprecation_warning

deprecation_warning(
    old="rllib.offline.off_policy_estimator",
    new="rllib.offline.estimators.off_policy_estimator",
    error=True,
)
