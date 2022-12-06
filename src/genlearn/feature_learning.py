## Imports
#Standard Library
from typing import NamedTuple, Callable, List
from numbers import Number

#JAX
import jax.scipy
import jax.numpy as jnp
import haiku as hk
import optax

#MISC
from .estimators import reduced_rank_fit

class TrainingState(NamedTuple):
    params: hk.Params
    avg_params: hk.Params
    opt_state: optax.OptState

def VAMP_score(
    time_lagged_data: jnp.ndarray, 
    feature_map: NamedTuple, 
    params: hk.Params, 
    reg: Number,
    rank: int,
    p: int = 2
    ):
    svals = reduced_rank_fit(time_lagged_data, feature_map, params, reg, rank).vals
    svals_p = jax.lax.pow(svals, 0.5*p)
    return -jnp.sum(svals_p)

#Training utils
def update(
    state: TrainingState, 
    data_batch: jnp.ndarray, 
    feature_map: NamedTuple, 
    optimiser: Callable,
    reg: Number,
    rank: int,
    p: int = 2
    ) -> TrainingState:
    """Learning rule (stochastic gradient descent)."""
    loss_and_grad_fn = jax.value_and_grad(VAMP_score)
    loss, gradients = loss_and_grad_fn(data_batch, feature_map, state.params, reg, rank, p)
    updates, opt_state = optimiser.update(gradients, state.opt_state)
    params = optax.apply_updates(state.params, updates)
    avg_params = optax.incremental_update(params, state.avg_params, step_size=0.001)
    return TrainingState(params, avg_params, opt_state)
