import pytest
import ray


@pytest.fixture(scope="module", autouse=True)
def _shutdown_ray_after_module():
    """Keeps a Ray instance left running by one test module from breaking the next."""
    yield
    ray.shutdown()
