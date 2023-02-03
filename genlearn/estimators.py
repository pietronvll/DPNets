##Imports
from typing import Union, Optional, Callable
import functools
#Scientific libs
#JAX
import jax.scipy
import jax.numpy as jnp
import jax.lax

import jax._src.typing
import jax._src.prng

from jaxtyping import Float, Complex, Array

#MISC
from einops import einsum 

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

    values, _tmp_vecs = jnp.linalg.eigh((_crcov.T)@_crcov)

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
    rank: Optional[int] = None,
    ) -> LinalgDecomposition:

    if rank is not None:
        _, idxs = jax.lax.top_k(fitted_estimator.values, rank)
        U = (fitted_estimator.vectors)[:, idxs]
    else:
        U = fitted_estimator.vectors

    #U@(U.T)@Tw = v w -> (U.T)@T@Uq = vq and w = Uq 
    values, Q = jnp.linalg.eig((U.T)@(cross_covariance@U))
    return LinalgDecomposition(values, U@Q)

@functools.partial(jax.vmap, in_axes=(0, 0, None), out_axes=0)
def sq_error_batch(
    input_features: Float[Array, "d"],
    output_features: Float[Array, "d"],
    estimator: Complex[Array, "d d"]
    ) -> float:
    err = output_features - jnp.dot(estimator.T, input_features)
    return jax.lax.square(jnp.linalg.norm(err))

def sq_error(
    input_data: Float[Array, "n d"],
    output_data: Float[Array, "n d"],
    estimator: Complex[Array, "d d"]
    ) -> float:
    return jnp.mean(sq_error_batch(input_data, output_data, estimator))

def naive_predict(
    featurized_x: Float[Array, "d"],
    fitted_estimator: RealLinalgDecomposition, 
    input_data: Float[Array, "n d"],
    output_raw_data: Float[Array, "n dim"],
    rank: Optional[int] = None,
    ) -> Float[Array, "dim"]:

    if rank is not None:
        _, idxs = jax.lax.top_k(fitted_estimator.values, rank)
        U = (fitted_estimator.vectors)[:, idxs]
    else:
        U = fitted_estimator.vectors
    x = einsum(
        featurized_x,
        U,
        U.T,
        input_data,
        output_raw_data,
        "d_in, d_in r, r d_out, n d_out, n dim -> dim"
    )
    num_data = input_data.shape[0]
    return jax.lax.reciprocal(num_data)*x
    
def preimage_predict(
    x: Float[Array, "dim"],
    feature_map: Callable,
    fitted_estimator: RealLinalgDecomposition, 
    input_data: Float[Array, "n d"],
    output_raw_data: Float[Array, "n dim"],
    rank: Optional[int] = None,
    ) -> Float[Array, "dim"]:

    if rank is not None:
        _, idxs = jax.lax.top_k(fitted_estimator.values, rank)
        U = (fitted_estimator.vectors)[:, idxs]
    else:
        U = fitted_estimator.vectors

    y0 = naive_predict(feature_map(x), fitted_estimator, input_data, output_raw_data, rank=rank)
    v_fmap = jax.vmap(feature_map, in_axes=0, out_axes=0)
    output_data = v_fmap(output_raw_data)
    num_data = input_data.shape[0]
    cross_covariance = (jax.lax.reciprocal(num_data))*einsum(input_data, output_data, "n dx, n dy -> dx dy")

    G_T = einsum(
        cross_covariance,
        U,
        U.T,
        "dx dy, dx r, r d -> dy d"
    )
    def RKHS_L2norm(y: Float[Array, "dim"]) -> float:
        return jax.lax.square(jnp.linalg.norm((G_T@feature_map(x)) - feature_map(y)))
    
    opt_results = jax.scipy.optimize.minimize(RKHS_L2norm, y0, "BFGS")

    return opt_results.x

