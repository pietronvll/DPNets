##Imports
from typing import Optional, Callable
import functools
#Scientific libs
#JAX
import jax.scipy
import jax.scipy.optimize
import jax.numpy as jnp
import jax.lax
import jax

from jaxtyping import Float, Complex, Array

#MISC
from einops import einsum 

from genlearn.typing import LinalgDecomposition, RealLinalgDecomposition
from genlearn.linalg import batch_spd_norm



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

    values, _tmp_vecs = jnp.linalg.eigh((_crcov.T)@_crcov) #Here, values are the squared singular values of C^{-1/2}_{X}C_{XY}

    vectors = Q@(rsqrt_Lambda@_tmp_vecs)
    _norms = batch_spd_norm(vectors, reg_input_covariance)
    vectors = vectors*(jax.lax.reciprocal(_norms))
    return RealLinalgDecomposition(values, vectors)

def randomized_reduced_rank_regression(
    input_covariance: Float[Array, "d d"],
    cross_covariance: Float[Array, "d d"], #C_{XY}
    tikhonov_reg: float,
    rank: int,
    key, #PRNGKey
    n_oversamples: int = 5, 
    iterated_power: int = 2,
    ) -> RealLinalgDecomposition:

    reg_input_covariance = input_covariance + tikhonov_reg*jnp.eye(input_covariance.shape[0], dtype=input_covariance.dtype)

    sketch = jax.random.normal(key, (reg_input_covariance.shape[0], rank + n_oversamples))
    _inv_cov_crosscov = jax.scipy.linalg.solve(reg_input_covariance, cross_covariance, assume_a='pos') #C_reg^{-1}@T
    Om = _inv_cov_crosscov@sketch
    for _ in range(iterated_power):
        Om = einsum(_inv_cov_crosscov, cross_covariance, Om, "din dout, dx dout, dx r -> din r")
    
    CPU_DEVICE = jax.devices('cpu')[0]
    #Moving arrays on the CPU as the nonsymmetric eig is not implemented on GPU
    # [!!!] Not efficient, repeating computations
    F_0 = jax.device_put(einsum(Om, cross_covariance, Om, "din rin, din dout, dout rout -> rin rout"), CPU_DEVICE)
    F_1 = jax.device_put(einsum(
        Om,
        cross_covariance,
        cross_covariance,
        _inv_cov_crosscov,
        Om,
        "d r, d e, f e, f g, g p -> r p"
    ), CPU_DEVICE)

    svals_sq, Q = jnp.linalg.eig(jnp.linalg.pinv(F_0)@F_1) #Here, svals_sq are the squared singular values of C^{-1/2}_{X}C_{XY}

    #Normalizing 
    # [TO CHECK] F_1 as defined may not be spd, but batch_spd_norm force its symmetrization. Is that correct?
    norms = batch_spd_norm(Q, F_1)*jnp.sqrt(svals_sq)
    Q = Q@jnp.diag(norms)

    return LinalgDecomposition(svals_sq, Om@Q)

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
    
    CPU_DEVICE = jax.devices('cpu')[0]
    #Moving arrays on the CPU as the nonsymmetric eig is not implemented on GPU
    U = jax.device_put(U, CPU_DEVICE)
    _xcov = jax.device_put(cross_covariance, CPU_DEVICE)
    #U@(U.T)@Tw = v w -> (U.T)@T@Uq = vq and w = Uq 
    values, Q = jnp.linalg.eig((U.T)@(_xcov@U))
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
    num_data = float(input_data.shape[0])
    return jax.lax.reciprocal(num_data)*x