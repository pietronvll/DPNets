import jax
import jax.numpy as jnp
from jaxtyping import Float, Array, Scalar
precision = jax.lax.Precision.HIGHEST

def spd_neg_pow(M: Float[Array, "d d"], exponent: Scalar = -1.0, epsilon: Scalar = 1e-6, strategy: str = 'trunc') -> Float[Array, "d d"]:
    """
    Truncated eigenvalue decomposition of A
    """
    w, v = jnp.linalg.eigh(M)
    if strategy == 'trunc':
        sanitized_w = jnp.where(w <= epsilon, 1.0, w)
        inv_w = jnp.where(w > epsilon, sanitized_w**exponent, 0.0)
        v = jnp.where(w > epsilon, v, 0.0)
    elif strategy == 'tikhonov':
        inv_w = (w + epsilon)**exponent
    else:
        raise NotImplementedError(f"Strategy {strategy} not implemented")
    return jnp.linalg.multi_dot([v, jnp.diag(inv_w), v.T], precision=precision)