## Imports
#Standard Library
from typing import NamedTuple
from numbers import Number

#JAX
import jax.scipy
import jax.numpy as jnp
import haiku as hk
import optax

#MISC
from einops import einsum
from misc import ln_series_coefficients

class TrainingState(NamedTuple):
    params: hk.Params
    avg_params: hk.Params
    opt_state: optax.OptState

def loss(params: hk.Params, data: jnp.ndarray, feature_map: NamedTuple, reg: Number, p: int = 2, rank: int = 0):
    order = data.shape[1] - 1 
    series_coeffs = ln_series_coefficients(order)
    svals = reduced_rank_GEP(params, data, feature_map, series_coeffs, reg).svals_sq
    svals_p = jax.lax.pow(svals, 0.5*p)
    if rank <= 0:
        return -jnp.sum(svals_p)
    else:
        return -jnp.sum(svals_p[:rank])

#Training utils
@jax.jit
def update(state: TrainingState, data_batch: jnp.ndarray, feature_map: NamedTuple, optimiser: Callable) -> TrainingState:
    """Learning rule (stochastic gradient descent)."""
    grads = jax.grad(loss)(state.params, data_batch, feature_map, CONFIG['opt']['tikhonov_reg'], CONFIG['opt']['VAMP_order'], CONFIG['opt']['rank'])
    updates, opt_state = optimiser.update(grads, state.opt_state)
    params = optax.apply_updates(state.params, updates)
    avg_params = optax.incremental_update(params, state.avg_params, step_size=0.001)
    return TrainingState(params, avg_params, opt_state)
