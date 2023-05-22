import jax
import jax.numpy as jnp
from jax.scipy.special import entr
from jaxtyping import Array, Float, Scalar
from DPNets.jax.linalg import spd_neg_pow
precision = jax.lax.Precision.HIGHEST

def DPNets_P(in_cov: Float[Array, "d d"], out_cov: Float[Array, "d d"], cross_cov: Float[Array, "d d"], epsilon: Scalar = 1e-6) -> Scalar:
    if epsilon == 0:
        M = jnp.linalg.multi_dot([jnp.linalg.pinv(in_cov), cross_cov, jnp.linalg.pinv(out_cov), cross_cov.T])
        return jnp.trace(M)
    else:
        inv_sqrt_in = spd_neg_pow(in_cov, exponent=-0.5, epsilon = epsilon)
        inv_sqrt_out = spd_neg_pow(out_cov, exponent=-0.5, epsilon = epsilon)
        M = jnp.linalg.multi_dot([inv_sqrt_in, cross_cov, inv_sqrt_out])
        return jnp.linalg.norm(M, ord='fro')**2

def DPNets_continuous_P(cov: Float[Array, "d d"], dCov: Float[Array, "d d"], epsilon: Scalar = 1e-6) -> Scalar:
    estimator = jnp.matmul(spd_neg_pow(cov, epsilon = epsilon), dCov, precision=precision)
    return jnp.trace(estimator)
    
def DPNets_S(in_cov: Float[Array, "d d"], out_cov: Float[Array, "d d"], cross_cov: Float[Array, "d d"]) -> Scalar:
    return jnp.linalg.norm(cross_cov, ord='fro')**2/(jnp.linalg.norm(in_cov, ord=2)*jnp.linalg.norm(out_cov, ord=2))

def vn_metric_reg(cov: Float[Array, "d d"], reg: Scalar = 1, epsilon: Scalar = 1e-6) -> Scalar:
    #Metric regularization based on Von Neumann entropy
    vals = jnp.linalg.eigvalsh(cov)
    vals = jnp.where(vals > epsilon, vals, 0)
    return reg*jnp.mean(1 - vals - entr(vals))

def fro_metric_reg(cov: Float[Array, "d d"], reg: Scalar = 1) -> Scalar:
    #Metric regularization based on squared Frobenius norm
    return reg*jnp.linalg.norm(cov - jnp.eye(cov.shape[0]), ord='fro')**2

def chapman_kolmogorov_reg(cov_01: Float[Array, "d d"], cov_12: Float[Array, "d d"],cov_02: Float[Array, "d d"], reg:Scalar = 1) -> Scalar:
    approx_cov_12 = jnp.matmul(cov_01, cov_12, precision=precision)
    return reg*jnp.linalg.norm(approx_cov_12 - cov_02, ord='fro')**2