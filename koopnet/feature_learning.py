## Imports
#Standard Library
from jaxtyping import Array, Float
#JAX
import jax.lax
import jax.numpy as jnp
import jax.scipy
#MISC

from koopnet.linalg import fro_norm, inv_sqrt

def VAMP_2(
    input_covariance: Float[Array, 'd d'],
    output_covariance: Float[Array, 'd d'],
    cross_covariance: Float[Array, 'd d'],
    strategy: str = 'tikhonov'
    ) -> Float:
    if strategy == 'pinv':
        M = jnp.linalg.multi_dot([jnp.linalg.pinv(input_covariance), cross_covariance, jnp.linalg.pinv(output_covariance), cross_covariance.T])
        return -1.0*jnp.trace(M)
    else:
        M = jnp.linalg.multi_dot([inv_sqrt(input_covariance, strategy=strategy), cross_covariance, inv_sqrt(output_covariance, strategy=strategy)])
        return -1.0*fro_norm(M)**2

def reVAMP(
    input_covariance: Float[Array, 'd d'],
    output_covariance: Float[Array, 'd d'],
    cross_covariance: Float[Array, 'd d'],
    vn_reg: float = 1.0
    ) -> Float:
    in_vals = jnp.linalg.eigvalsh(input_covariance)
    in_vals = jnp.clip(in_vals, a_min = 0)
    out_vals = jnp.linalg.eigvalsh(output_covariance)
    out_vals = jnp.clip(out_vals, a_min = 0)
    obj = (fro_norm(cross_covariance)**2)/(jnp.amax(in_vals)*jnp.amax(out_vals))
    reg = vn_reg*(von_neumann_entropy(in_vals) + von_neumann_entropy(out_vals))
    return -1.0*(obj + reg)

def von_neumann_entropy(clipped_eigh: Float[Array, 'd']) -> Float:
    return jnp.sum(jax.scipy.special.entr(clipped_eigh) + clipped_eigh) - clipped_eigh.shape[0]
