from __future__ import annotations

from typing import TYPE_CHECKING

from rllib.utils.annotations import OldAPIStack, override
from rllib.utils.exploration.exploration import Exploration
from rllib.utils.framework import try_import_tf

if TYPE_CHECKING:
    from rllib.models.action_dist import ActionDistribution
    from rllib.utils.typing import TensorType

tf1, tf, tfv = try_import_tf()


@OldAPIStack
class ThompsonSampling(Exploration):
    @override(Exploration)
    def get_exploration_action(
        self,
        action_distribution: ActionDistribution,
        timestep: int | TensorType,
        explore: bool = True,
    ):
        if self.framework == "torch":
            return self._get_torch_exploration_action(action_distribution, explore)
        elif self.framework == "tf2":
            return self._get_tf_exploration_action(action_distribution, explore)
        else:
            raise NotImplementedError

    def _get_torch_exploration_action(self, action_dist, explore):
        if explore:
            return action_dist.inputs.argmax(dim=-1), None
        else:
            scores = self.model.predict(self.model.current_obs())
            return scores.argmax(dim=-1), None

    def _get_tf_exploration_action(self, action_dist, explore):
        action = tf.argmax(
            tf.cond(
                pred=explore,
                true_fn=lambda: action_dist.inputs,
                false_fn=lambda: self.model.predict(self.model.current_obs()),
            ),
            axis=-1,
        )
        return action, None
