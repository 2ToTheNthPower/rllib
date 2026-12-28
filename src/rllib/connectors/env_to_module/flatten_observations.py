from functools import partial

from rllib.connectors.common.flatten_observations import FlattenObservations

FlattenObservations = partial(FlattenObservations, as_learner_connector=False)
