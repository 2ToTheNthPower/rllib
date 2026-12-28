from rllib.offline.feature_importance import FeatureImportance

__all__ = ["FeatureImportance"]

from ray._common.deprecation import deprecation_warning

deprecation_warning(
    "rllib.offline.estimators.feature_importance.FeatureImportance",
    "rllib.offline.feature_importance.FeatureImportance",
    error=True,
)
