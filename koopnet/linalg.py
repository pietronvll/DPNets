from jaxtyping import Complex, Float, Array

import jax
import jax.numpy as jnp
from jaxtyping import Float, Array, Scalar
from koopnet.typing import RealLinalgDecomposition
precision = jax.lax.Precision.HIGHEST

@jax.jit
def spd_norm(vec: Complex[Array, "n"], spd_matrix: Float[Array, "n n"]) -> Float:
     _v = jnp.dot(spd_matrix, vec)
     _v_T = jnp.dot(spd_matrix.T, vec)
     return jnp.sqrt(0.5*((jnp.vdot(vec, _v + _v_T)).real))

batch_spd_norm = jax.jit(jax.vmap(spd_norm, in_axes=(1, None), out_axes=0)) # (vecs: Complex[Array, "n r"], spd_matrix: Float[Array, "n n"]) -> Float[Array, "r"]

def generalized_eigh(A: Float[Array, "n n"], B: Float[Array, "n n"]) -> RealLinalgDecomposition:
     #A workaround to solve a real symmetric GEP Av = \lambda Bv problem in JAX. (!! Not numerically efficient)
     Lambda, Q = jnp.linalg.eigh(B)
     rsqrt_Lambda = jnp.diag(jax.lax.rsqrt(Lambda))
     sqrt_B = Q@rsqrt_Lambda
     _A = 0.5*(sqrt_B.T@(A@sqrt_B) + sqrt_B.T@((A.T)@sqrt_B)) #Force Symmetrization
     values, _tmp_vecs = jnp.linalg.eigh(_A) 
     vectors = Q@(rsqrt_Lambda@_tmp_vecs)
     return RealLinalgDecomposition(values, vectors)

def fro_norm(M:Float[Array, 'd d']) -> Float:
     return jnp.linalg.norm(M, ord='fro')

def op_norm(M:Float[Array, 'd d']) -> Float:
     return jnp.linalg.norm(M, ord=2)

def inv_sqrt(M: Float[Array, "d d"], epsilon: Scalar = 1e-6, strategy: str = 'trunc') -> Float[Array, "d d"]:
    """
    Truncated eigenvalue decomposition of A
    """
    w, v = jnp.linalg.eigh(M)
    if strategy == 'trunc':
        inv_w = jnp.where(w > epsilon, w**(-0.5), 0.0)
        v = jnp.where(w > epsilon, v, 0.0)
    elif strategy == 'tikhonov':
        inv_w = (w + epsilon)**(-0.5)
    else:
        raise NotImplementedError(f"Strategy {strategy} not implemented")
    return jnp.linalg.multi_dot([v, jnp.diag(inv_w), v.T], precision=precision)