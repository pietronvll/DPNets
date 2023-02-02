##Imports
#Scientific libs
import numpy as np
#JAX
import jax.scipy
import jax.numpy as jnp
from jax.lax import conv, top_k
from jaxtyping import Float


#MISC
from einops import einsum, rearrange

from genlearn.typing import LinalgDecomposition
from genlearn.linalg import batch_spd_norm

def reduced_rank_regression(
    input_covariance: Float[np.ndarray, "n n"],
    cross_covariance: Float[np.ndarray, "n n"], #C_{XY}
    tikhonov_reg: float,
    rank: int
    ) -> Float[np.ndarray, "n r"]:

    reg_input_covariance = input_covariance + tikhonov_reg*jnp.eye(input_covariance.shape[0], dtype=input_covariance.dtype)

    #A trick to avoid generalized eigenvalue problem (not yet implemented)
    Lambda, Q = jnp.linalg.eigh(reg_input_covariance)
    sqrt_Lambda = jnp.diag(jnp.sqrt(Lambda))
    _A = ((cross_covariance.T)@Q)@sqrt_Lambda
    values, _tmp_vecs = jnp.linalg.eigh((_A.T)@_A)
    vectors = Q@(sqrt_Lambda@_tmp_vecs)
    vector_norms = batch_spd_norm(vectors, reg_input_covariance)
    vectors = vectors*(vector_norms**-1)
    _, idxs = top_k(values, rank)
    return vectors.at[idxs]




    L = jnp.linalg.cholesky(B)
    L_inv = jnp.linalg.inv(L)
    A_redo = L_inv.dot(A).dot(L_inv.T)
    return jnp.linalg.eigh( A_redo )



def convolve_trajectory(X: jnp.array, weights: jnp.array) -> jnp.array:
    lhs = rearrange(X, "pts feats -> feats 1 pts")
    rhs = rearrange(weights, "weights -> 1 1 weights")
    res = conv(lhs, rhs, [1], 'VALID')
    return rearrange(res, "feats 1 pts -> pts feats")

def covariances(X: jnp.array, weights: jnp.array) -> Tuple:
    _weighted_data = convolve_trajectory(X, weights)
    num_pts = _weighted_data.shape[0]
    nrm = jnp.sqrt(num_pts)**-1
    input_data = X[:num_pts]
    input_cov = einsum(nrm*input_data, nrm*input_data, "pts feats_in, pts feats_out -> feats_in feats_out")
    cross_cov = einsum(nrm*input_data, nrm*_weighted_data, "pts feats_in, pts feats_out -> feats_in feats_out")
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