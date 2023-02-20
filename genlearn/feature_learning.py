## Imports
#Standard Library
from jaxtyping import Array, Float
#JAX
import jax.lax
import jax.numpy as jnp
import jax.scipy
#MISC

from genlearn.estimators import reduced_rank_regression
from genlearn.linalg import op_norm, fro_norm

def RRR_VAMP_score(
    input_covariance: Float[Array, 'd d'],
    cross_covariance: Float[Array, 'd d'],
    tikhonov_reg: float = 1e-6,
    p: int = 2
    ) -> Float:
    """Modification of the VAMP score according to the Reduced Rank regression paradigm

    Args:
        input_covariance (Float[Array, &#39;d d&#39;])
        cross_covariance (Float[Array, &#39;d d&#39;])
        tikhonov_reg (float, optional): Tikhonov regularization. Defaults to 1e-6.
        p (int, optional): parameter. Defaults to 2.

    Returns:
        Float: VAMP score.
    """
    svals = reduced_rank_regression(input_covariance, cross_covariance, tikhonov_reg).values
    svals_p = jax.lax.pow(svals, 0.5*p)
    return jnp.sum(svals_p)

def von_neumann_entropy(matrix: Float[Array, 'd d']) -> Float[Array, 'd d']:
    vals = jnp.linalg.eigvalsh(matrix)
    vals = jnp.clip(vals, a_min = 0)
    return jnp.sum(jax.scipy.special.entr(vals) + vals)

def VN_relaxation_v1(
    input_covariance: Float[Array, 'd d'],
    output_covariance: Float[Array, 'd d'],
    cross_covariance: Float[Array, 'd d'],
    vn_reg: float = 1.0
    ) -> Float:
    return -1.0*(fro_norm(cross_covariance)**2 + vn_reg*von_neumann_entropy(input_covariance) + vn_reg*von_neumann_entropy(output_covariance))

def VN_relaxation_v2(
    input_covariance: Float[Array, 'd d'],
    output_covariance: Float[Array, 'd d'],
    cross_covariance: Float[Array, 'd d'],
    vn_reg: float = 1.0
    ) -> Float:
    obj = (fro_norm(cross_covariance)**2)/(op_norm(input_covariance)*op_norm(output_covariance))
    reg = vn_reg*(von_neumann_entropy(input_covariance) + von_neumann_entropy(output_covariance))
    return -1.0*(obj + reg)