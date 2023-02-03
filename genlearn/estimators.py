##Imports
from typing import Union
#Scientific libs
import numpy as np
#JAX
import jax.scipy
import jax.numpy as jnp
import jax.lax

import jax._src.typing
import jax._src.prng

from jaxtyping import Float, Complex, Array

#MISC
from einops import einsum, rearrange

from genlearn.typing import LinalgDecomposition, RealLinalgDecomposition
from genlearn.linalg import batch_spd_norm


KeyArray = Union[jax._src.typing.Array, jax._src.prng.PRNGKeyArray]

def reduced_rank_regression(
    input_covariance: Float[Array, "d d"],
    cross_covariance: Float[Array, "d d"], #C_{XY}
    tikhonov_reg: float,
    ) -> RealLinalgDecomposition:

    reg_input_covariance = input_covariance + tikhonov_reg*jnp.eye(input_covariance.shape[0], dtype=input_covariance.dtype)

    #A workaround to solve a symmetric GEP problem. (!! Not numerically efficient)
    Lambda, Q = jnp.linalg.eigh(reg_input_covariance)
    rsqrt_Lambda = jnp.diag(jax.lax.rsqrt(Lambda))
    _crcov = ((cross_covariance.T)@Q)@rsqrt_Lambda
    _crcov_H = jnp.conj(_crcov.T)

    values, _tmp_vecs = jnp.linalg.eigh(_crcov_H@_crcov)

    vectors = Q@(rsqrt_Lambda@_tmp_vecs)
    _norms = batch_spd_norm(vectors, reg_input_covariance)
    vectors = vectors*(jax.lax.reciprocal(_norms))
    return RealLinalgDecomposition(values, vectors)

def randomized_reduced_rank_regression(
    input_covariance: Float[Array, "d d"],
    cross_covariance: Float[Array, "d d"], #C_{XY}
    tikhonov_reg: float,
    key: KeyArray, #PRNGKey
    n_oversamples: int = 5, 
    iterated_power: int = 2,
    ) -> RealLinalgDecomposition:
    raise NotImplementedError

def tikhonov_regression(
    input_covariance: Float[Array, "d d"],
    tikhonov_reg: float,
    ) -> RealLinalgDecomposition:

    reg_input_covariance = input_covariance + tikhonov_reg*jnp.eye(input_covariance.shape[0], dtype=input_covariance.dtype)

    Lambda, Q = jnp.linalg.eigh(reg_input_covariance)
    rsqrt_Lambda = jnp.diag(jax.lax.rsqrt(Lambda))
    return RealLinalgDecomposition(Lambda, Q@rsqrt_Lambda)

#Functions to add: training error, test error, reconstruction (naive and via pre-image)
def eig(
    fitted_estimator: RealLinalgDecomposition, 
    cross_covariance: Float[Array, "d d"],
    rank: int,
    ) -> LinalgDecomposition:
    _, idxs = jax.lax.top_k(fitted_estimator.values, rank)
    U = (fitted_estimator.vectors)[:, idxs]
    U_H = jnp.conj(U.T)
    #U@(U.T)@Tw = v w -> (U.T)@T@Uq = vq and w = Uq 
    values, Q = jnp.linalg.eig((U_H)@(cross_covariance@U))
    return LinalgDecomposition(values, U@Q)

def sq_error_single(
    input_features: Float[Array, "d"],
    output_features: Float[Array, "d"],
    estimator: Complex[Array, "d d"]
    ) -> float:
    estimator_H = jnp.conj(estimator.T)
    err = output_features - jnp.dot(estimator_H, input_features)
    return jax.lax.square(jnp.linalg.norm(err))

sq_error_batch = jax.vmap(sq_error_single, in_axes=(0, 0, None), out_axes=0)

def sq_error(
    input_data: Float[Array, "n d"],
    output_data: Float[Array, "n d"],
    estimator: Complex[Array, "d d"]
    ) -> float:
    return jnp.mean(sq_error_batch(input_data, output_data, estimator))