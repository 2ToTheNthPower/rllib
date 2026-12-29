import pytest

from rllib.algorithms.appo.utils import CircularBuffer


class _Batch:
    def __init__(self, env_steps):
        self._env_steps = env_steps

    def env_steps(self):
        return self._env_steps


def _check_counts(buffer):
    stats = buffer.get_stats()
    assert stats["total_puts"] * stats["iterations_per_batch"] == (
        stats["total_gets"] + stats["total_dropped"] + stats["size"]
    )
    return stats


def test_counts_gets_and_dropped_samples():
    buffer = CircularBuffer(num_batches=2, iterations_per_batch=3)
    for i in range(5):
        buffer.put((_Batch(10), {}))
        buffer.get()
        stats = _check_counts(buffer)
        assert stats["total_gets"] == i + 1
    assert stats["total_dropped"] > 0


@pytest.mark.parametrize("sampled_slot", [0, 1, 2])
def test_put_reports_partially_sampled_batch_as_dropped(sampled_slot):
    buffer = CircularBuffer(num_batches=1, iterations_per_batch=3)
    assert buffer.put((_Batch(10), {})) == 0
    # Sample exactly one of the three slots.
    buffer._rng = type("Rng", (), {"choice": lambda _, x: sorted(x)[sampled_slot]})()
    buffer.get()

    assert buffer.put((_Batch(20), {})) == 10
    assert _check_counts(buffer)["total_dropped"] == 2


def test_put_does_not_report_fully_sampled_batch_as_dropped():
    buffer = CircularBuffer(num_batches=1, iterations_per_batch=2)
    buffer.put((_Batch(10), {}))
    buffer.get()
    buffer.get()

    assert buffer.put((_Batch(20), {})) == 0
    assert _check_counts(buffer)["total_dropped"] == 0
