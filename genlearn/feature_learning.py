## Imports
#Standard Library
from jaxtyping import Array, Float
#JAX
import jax.lax
import jax.numpy as jnp
import jax.scipy
#MISC

from genlearn.estimators import reduced_rank_regression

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
    return jnp.sum(jax.scipy.special.entr(vals + 1e-7) + vals)

def VN_score(
    input_covariance: Float[Array, 'd d'],
    output_covariance: Float[Array, 'd d'],
    cross_covariance: Float[Array, 'd d'],
    vn_reg: float = 1.0
    ) -> Float:

    return -1.0*(jnp.linalg.norm(cross_covariance, ord='fro')**2 + vn_reg*von_neumann_entropy(input_covariance) + vn_reg*von_neumann_entropy(output_covariance))