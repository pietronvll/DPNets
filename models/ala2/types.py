from typing import NamedTuple
import haiku as hk
import optax
from jaxtyping import Float, Array


class TrainingState(NamedTuple):
    params:hk.Params
    opt_state:optax.OptState

class ALA2_data(NamedTuple):
    dihedrals: Float[Array, '...']
    distances: Float[Array, '...']
    positions: Float[Array, '...']

class ML_Datasets(NamedTuple):
    train: Float[Array, '...']
    test: Float[Array, '...']
    validation: Float[Array, '...']