## Imports
#Standard Library
from jaxtyping import Array, Float
#JAX
import jax.lax
import jax.numpy as jnp
import jax.scipy
#MISC

from genlearn.linalg import op_norm, fro_norm, inv_sqrt

def VAMP_score(
    input_covariance: Float[Array, 'd d'],
    output_covariance: Float[Array, 'd d'],
    cross_covariance: Float[Array, 'd d'],
    p: int = 2
    ) -> Float:
    M = jnp.linalg.multi_dot([inv_sqrt(input_covariance), cross_covariance, inv_sqrt(output_covariance)])
    return -1.0*fro_norm(M)**p

def von_neumann_entropy(matrix: Float[Array, 'd d']) -> Float[Array, 'd d']:
    vals = jnp.linalg.eigvalsh(matrix)
    vals = jnp.clip(vals, a_min = 0)
    return jnp.sum(jax.scipy.special.entr(vals) + vals)

def VN_relaxation(
    input_covariance: Float[Array, 'd d'],
    output_covariance: Float[Array, 'd d'],
    cross_covariance: Float[Array, 'd d'],
    vn_reg: float = 1.0
    ) -> Float:
    obj = (fro_norm(cross_covariance)**2)/(op_norm(input_covariance)*op_norm(output_covariance))
    reg = vn_reg*(von_neumann_entropy(input_covariance) + von_neumann_entropy(output_covariance))
    return -1.0*(obj + reg)