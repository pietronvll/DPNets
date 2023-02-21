from typing import NamedTuple
import haiku as hk
import optax

class TrainingState(NamedTuple):
    params:hk.Params
    opt_state:optax.OptState