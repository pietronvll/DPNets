## Imports
#Standard Library
from typing import Callable, Any
from jaxtyping import Array, Float
#JAX
import jax.lax
import jax.numpy as jnp
import numpy as np
#MISC

from genlearn.estimators import reduced_rank_regression

def RRR_VAMP_score(
    input_covariance: Float[Array, 'd d'],
    output_covariance: Float[Array, 'd d'],
    tikhonov_reg: float = 1e-6,
    p: int = 2
    ) -> Float:
    """Modification of the VAMP score according to the Reduced Rank regression paradigm

    Args:
        input_covariance (Float[Array, &#39;d d&#39;])
        output_covariance (Float[Array, &#39;d d&#39;])
        tikhonov_reg (float, optional): Tikhonov regularization. Defaults to 1e-6.
        p (int, optional): parameter. Defaults to 2.

    Returns:
        Float: VAMP score.
    """
    svals = reduced_rank_regression(input_covariance, output_covariance, tikhonov_reg).values
    svals_p = jax.lax.pow(svals, 0.5*p)
    return jnp.sum(svals_p)