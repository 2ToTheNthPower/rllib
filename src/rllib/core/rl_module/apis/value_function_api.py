from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Any

from ray.util.annotations import PublicAPI

if TYPE_CHECKING:
    from rllib.utils.typing import TensorType


@PublicAPI(stability="alpha")
class ValueFunctionAPI(abc.ABC):
    """An API to be implemented by RLModules for handling value function-based learning.

    RLModules implementing this API must override the `compute_values` method.
    """

    @abc.abstractmethod
    def compute_values(
        self,
        batch: dict[str, Any],
        embeddings: Any | None = None,
    ) -> TensorType:
        """Computes the value estimates given `batch`.

        Args:
            batch: The batch to compute value function estimates for.
            embeddings: Optional embeddings already computed from the `batch` (by
                another forward pass through the model's encoder (or other subcomponent
                that computes an embedding). For example, the caller of thie method
                should provide `embeddings` - if available - to avoid duplicate passes
                through a shared encoder.

        Returns:
            A tensor of shape (B,) or (B, T) (in case the input `batch` has a
            time dimension. Note that the last value dimension should already be
            squeezed out (not 1!).
        """
