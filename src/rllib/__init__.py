import logging

from ray._common.usage import usage_lib
from ray._private import worker
from ray.tune.registry import (
    TRAINABLE_CLASS,
    _global_registry,
    register_trainable,
)

from rllib.env.base_env import BaseEnv
from rllib.env.external_env import ExternalEnv
from rllib.env.multi_agent_env import MultiAgentEnv
from rllib.env.vector_env import VectorEnv
from rllib.evaluation.rollout_worker import RolloutWorker
from rllib.policy.policy import Policy
from rllib.policy.sample_batch import SampleBatch
from rllib.policy.tf_policy import TFPolicy
from rllib.policy.torch_policy import TorchPolicy


def _setup_logger():
    logger = logging.getLogger("rllib")
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s\t%(levelname)s %(filename)s:%(lineno)s -- %(message)s"
        )
    )
    logger.addHandler(handler)
    logger.propagate = False


def _register_all():
    from rllib.algorithms.registry import ALGORITHMS, _get_algorithm_class

    for key in [
        *ALGORITHMS,
        "__fake",
        "__sigmoid_fake_data",
        "__parameter_tuning",
    ]:
        # Don't overwrite a user's own trainable of the same name.
        if not _global_registry.contains(TRAINABLE_CLASS, key):
            register_trainable(key, _get_algorithm_class(key))


_setup_logger()

# Tune only knows how to look up algorithm names (e.g. "PPO") in `ray.rllib`, so this
# standalone package has to register its own algorithms. Tune's registry is lost on
# `ray.shutdown()`, hence register again after each `ray.init()`.
_register_all()
worker._post_init_hooks.append(_register_all)

usage_lib.record_library_usage("rllib")

__all__ = [
    "BaseEnv",
    "ExternalEnv",
    "MultiAgentEnv",
    "Policy",
    "RolloutWorker",
    "SampleBatch",
    "TFPolicy",
    "TorchPolicy",
    "VectorEnv",
]
