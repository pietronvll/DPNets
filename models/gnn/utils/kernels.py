from typing import Optional
import jax.numpy as jnp
import jax
from jaxtyping import Float, Array

@jax.jit
def balanced_1D_wasserstein(
    centers_1: Float[Array, "n"],
    centers_2: Float[Array, "n"],  
    p:int = 2
) -> float:
    """
    Computes the balanced 1D Wasserstein distance between two distributions.
    This is the same as the Lp norm between the two distributions.
    """
    sorted_1 = jnp.sort(centers_1)
    sorted_2 = jnp.sort(centers_2)
    num_centers = sorted_1.shape[0]
    C = float(num_centers)**(-1.0/p)
    return C*jnp.linalg.norm(sorted_1 - sorted_2, ord=p)

@jax.jit
def general_1D_wasserstein(
    centers_1: Float[Array, "n"],
    centers_2: Float[Array, "m"],
    weights_1: Float[Array, "n"],
    weights_2: Float[Array, "m"],
    p:int = 2
) -> float:
    sort_perm_1 = jnp.argsort(centers_1)
    sort_perm_2 = jnp.argsort(centers_2)
    sorted_1 = centers_1[sort_perm_1]
    sorted_2 = centers_2[sort_perm_2]
    sorted_weights_1 = weights_1[sort_perm_1]
    sorted_weights_2 = weights_2[sort_perm_2]
    cumsum_1 = jnp.cumsum(sorted_weights_1)
    cumsum_2 = jnp.cumsum(sorted_weights_2)
    cum_weights = jnp.union1d(cumsum_1, cumsum_2)
    bin_idxs_1 = jnp.digitize(cum_weights, cumsum_1, right=True)
    bin_idxs_2 = jnp.digitize(cum_weights, cumsum_2, right=True)
    norms = jnp.diff(cum_weights, prepend=0.0)
    return jnp.sum(norms*jnp.abs(sorted_1[bin_idxs_1] - sorted_2[bin_idxs_2])**p)**(1.0/p)
