#!/usr/bin/env python
import sys

import pytest

from rllib.algorithms import ppo


def test_dont_import_torch_error(monkeypatch):
    """Check error being thrown, if torch not installed but configured."""
    # Do not import torch for testing purposes.
    monkeypatch.setenv("RLLIB_TEST_NO_TORCH_IMPORT", "1")
    config = (
        ppo.PPOConfig()
        .api_stack(
            enable_env_runner_and_connector_v2=False,
            enable_rl_module_and_learner=False,
        )
        .environment("CartPole-v1")
        .framework("torch")
    )
    with pytest.raises(ImportError, match="However, no installation was found"):
        config.build()


if __name__ == "__main__":
    sys.exit(pytest.main(["-v", __file__]))
