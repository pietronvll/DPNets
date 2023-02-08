from jaxtyping import Complex, Float, Array

import jax
import jax.numpy as jnp
from genlearn.typing import RealLinalgDecomposition

@jax.jit
def spd_norm(vec: Complex[Array, "n"], spd_matrix: Float[Array, "n n"]) -> Float[Array, ""]:
     _v = jnp.dot(spd_matrix, vec)
     _v_T = jnp.dot(spd_matrix.T, vec)
     return jnp.sqrt(0.5*((jnp.vdot(vec, _v + _v_T)).real))

batch_spd_norm = jax.jit(jax.vmap(spd_norm, in_axes=(1, None), out_axes=0)) # (vecs: Complex[Array, "n r"], spd_matrix: Float[Array, "n n"]) -> Float[Array, "r"]

def generalized_eigh(A: Float[Array, "n n"], B: Float[Array, "n n"]) -> RealLinalgDecomposition:
     