import jax
import jax.numpy as jnp
from jax.scipy.special import entr
from jaxtyping import Array, Float, Scalar
from koopnet.linalg import inv_sqrt
precision = jax.lax.Precision.HIGHEST

def deep_proj_P(in_cov: Float[Array, "d d"], out_cov: Float[Array, "d d"], cross_cov: Float[Array, "d d"], eps: Scalar = 1e-6) -> Scalar:
    if eps == 0:
        M = jnp.linalg.multi_dot([jnp.linalg.pinv(in_cov), cross_cov, jnp.linalg.pinv(out_cov), cross_cov.T])
        return jnp.trace(M)
    else:
        M = jnp.linalg.multi_dot([inv_sqrt(in_cov, strategy='trunc', epsilon = eps), cross_cov, inv_sqrt(out_cov, strategy='trunc', epsilon = eps)])
        return jnp.linalg.norm(M, ord='fro')**2

def deep_proj_S(in_cov: Float[Array, "d d"], out_cov: Float[Array, "d d"], cross_cov: Float[Array, "d d"]) -> Scalar:
    return jnp.linalg.norm(cross_cov, ord='fro')**2/(jnp.linalg.norm(in_cov, ord=2)*jnp.linalg.norm(out_cov, ord=2))

def metric_reg(cov: Float[Array, "d d"], reg: Scalar = 1, eps: Scalar = 1e-6) -> Scalar:
    vals = jnp.linalg.eigvalsh(cov)
    vals = jnp.where(vals > eps, vals, 0)
    return reg*jnp.mean(1 - vals - entr(vals))

def fro_metric_reg(cov: Float[Array, "d d"], reg: Scalar = 1) -> Scalar:
    return reg*jnp.linalg.norm(cov - jnp.eye(cov.shape[0]), ord='fro')**2

def chapman_kolmogorov_reg(cov_01: Float[Array, "d d"], cov_12: Float[Array, "d d"],cov_02: Float[Array, "d d"], reg:Scalar = 1) -> Scalar:
    approx_cov_12 = jnp.matmul(cov_01, cov_12, precision=precision)
    return reg*jnp.linalg.norm(approx_cov_12 - cov_12, ord='fro')**2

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
