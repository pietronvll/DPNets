##Imports
#Standard Library
from typing import NamedTuple, Tuple
from numbers import Number

#JAX
import jax.scipy
import jax.numpy as jnp
from jax.lax import conv

#MISC
from einops import einsum, rearrange

class LinalgDecomposition(NamedTuple):
    vals: jnp.ndarray
    vecs: jnp.ndarray

def poly_newton_method(y: jnp.array, poly_coefs: jnp.array, tol:float = 1e-8) -> jnp.array:
    x = jnp.ones_like(y)
    poly_der = jnp.polyder(poly_coefs)
    _y = jnp.polyval(poly_coefs, x)
    error = jnp.linalg.norm(y - _y)
    while error > tol:
        x =  x - jnp.polyval(poly_coefs, x)/jnp.polyval(poly_der, x)
        _y = jnp.polyval(poly_coefs, x)
        error = jnp.linalg.norm(y - _y)
    return x

def log_conv(X: jnp.array, weights: jnp.array) -> jnp.array:
    lhs = rearrange(X, "pts feats -> feats 1 pts")
    rhs = rearrange(weights, "weights -> 1 1 weights")
    res = conv(lhs, rhs, [1], 'VALID')
    return rearrange(res, "feats 1 pts -> pts feats")

def covariances(X: jnp.array, weights: jnp.array) -> jnp.array:
    _log_conv_sum = log_conv(X, weights)
    num_pts = _log_conv_sum.shape[0]
    nrm = jnp.sqrt(num_pts)**-1
    input_data = X[:num_pts]
    input_cov = einsum(nrm*input_data, nrm*input_data, "pts feats_in, pts feats_out -> feats_in feats_out")
    cross_cov = einsum(nrm*input_data, nrm*_log_conv_sum, "pts feats_in, pts feats_out -> feats_in feats_out")
    return (input_cov, cross_cov)    

def randomized_reduced_rank_fit(
        covariances: Tuple,
        rng_seed: int, 
        reg: Number,
        rank: int, 
        n_oversamples: int = 5, 
        iterated_power: int = 2
    ) -> LinalgDecomposition:

    input_cov, cross_cov = covariances
    input_cov += reg*jnp.eye(input_cov.shape[0], dtype=input_cov.dtype)
    
    rng_key = jax.random.PRNGKey(rng_seed)
    sketch = jax.random.normal(rng_key, (input_cov.shape[0], rank + n_oversamples))

    _inv_cov_crosscov = jax.scipy.linalg.solve(input_cov, cross_cov, assume_a='pos') #C_reg^{-1}@T
    Om = _inv_cov_crosscov@sketch

    for _ in range(iterated_power):
        Om = _inv_cov_crosscov@((cross_cov.T)@Om)

    # [!!!] Not efficient, repeating computations
    F_0 = (Om.T)@(cross_cov@Om)
    F_1 = (Om.T)@(cross_cov@((cross_cov.T)@(_inv_cov_crosscov@Om)))
    svals_sq, Q = jnp.linalg.eig(jnp.linalg.pinv(F_0)@F_1)
    #Normalizing 
    norms_sq = jnp.sum(Q*(F_1@Q), axis=0)
    Q = Q@jnp.diag(jnp.sqrt(norms_sq))
    #Ordering and truncating
    sort_perm = jnp.flip(jnp.argsort(svals_sq))
    svals_sq = svals_sq[sort_perm][:rank]
    Q = Q[:, sort_perm][:,:rank]
    return LinalgDecomposition(svals_sq, Om@(Q@jnp.diag(jnp.sqrt(svals_sq))))

def reduced_rank_fit(
        covariances: Tuple,
        reg: Number,
        rank: int, 
    ) -> LinalgDecomposition:
    input_cov, cross_cov = covariances
    input_cov += reg*jnp.eye(input_cov.shape[0], dtype=input_cov.dtype)

    _inv_cov_crosscov = jax.scipy.linalg.solve(input_cov, cross_cov, assume_a='pos') #C_reg^{-1}@T
    svals_sq, Q = jnp.linalg.eig(_inv_cov_crosscov@(cross_cov.T))

    #Ordering and truncating
    sort_perm = jnp.flip(jnp.argsort(svals_sq.real))
    svals_sq = (svals_sq[sort_perm][:rank]).real
    #Eigenvector normalization:    
    Q = Q[:, sort_perm][:,:rank]  
    evecs_norm = jnp.sqrt(jnp.sum((Q.conj())*(input_cov@Q), axis = 0))
    return LinalgDecomposition(svals_sq, Q@jnp.diag(evecs_norm**-1))

def ridge_eig(
        covariances: Tuple,
        reg: Number,
    ) -> LinalgDecomposition:
    input_cov, cross_cov = covariances
    input_cov = input_cov + reg*jnp.eye(input_cov.shape[0], dtype=input_cov.dtype)

    _inv_cov_crosscov = jax.scipy.linalg.solve(input_cov, cross_cov, assume_a='pos') #C_reg^{-1}@T
    vals, Q = jnp.linalg.eig(_inv_cov_crosscov)
    return LinalgDecomposition(vals, Q)

def eig(fitted_reducedrank: LinalgDecomposition, cross_cov: jnp.array) -> LinalgDecomposition:
    U = fitted_reducedrank.vecs
    #U@(U.T)@Tw = v w -> (U.T)@T@Uq = vq and w = Uq 
    vals, Q = jnp.linalg.eig((U.T)@(cross_cov@U))
    return LinalgDecomposition(vals, U@Q)