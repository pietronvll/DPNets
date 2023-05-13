import jax
import jax.numpy as jnp
from jax.scipy.special import entr
from jaxtyping import Array, Float, Scalar
precision = jax.lax.Precision.HIGHEST

@jax.jit
def potential(x: Scalar) -> Scalar:
    """
    See Example 1 of "Modeling Molecular Kinetics with tICA and the Kernel Trick" 10.1021/ct5007357
    """
    return 4*(x**8+ 0.8*jnp.exp(-80*(x**2)) +  0.2*jnp.exp(-80*((x - 0.5)**2)) + 0.5*jnp.exp(-40*((x + 0.5)**2)))

_dpot = jax.grad(potential) #Derivative of potential
dpot = jax.vmap(_dpot) #Batched derivative of potential
d2pot = jax.vmap(jax.grad(_dpot)) #Batched second derivative of potential

def deep_proj_P(cov: Float[Array, "d d"], dCov: Float[Array, "d d"], eps: Scalar = 1e-6) -> Scalar:
    estimator = jnp.matmul(spd_inv(cov, eps = eps), dCov, precision=precision)
    return jnp.trace(estimator)

def deep_proj_S(cov: Float[Array, "d d"], dCov: Float[Array, "d d"]) -> Scalar:
    op_norm = jnp.linalg.norm(cov, ord=2)
    return jnp.trace(dCov)/op_norm

def metric_reg(cov: Float[Array, "d d"], reg: Scalar = 1) -> Scalar:
    vals = jnp.clip(jnp.linalg.eigvalsh(cov), a_min = 0)
    return reg*jnp.mean(1 - vals - entr(vals))

def spd_inv(A: Float[Array, "d d"], eps: Scalar = 1e-6, strategy: str = 'trunc') -> Float[Array, "d d"]:
    """
    Truncated eigenvalue decomposition of A
    """
    w, v = jnp.linalg.eigh(A)
    if strategy == 'trunc':
        inv_w = jnp.where(w > eps, w**-1, 0.0)
        v = jnp.where(w > eps, v, 0.0)
    elif strategy == 'tikhonov':
        inv_w = (w + eps)**-1
    else:
        raise NotImplementedError(f"Strategy {strategy} not implemented")
    return jnp.linalg.multi_dot([v, jnp.diag(inv_w), v.T], precision=precision)
