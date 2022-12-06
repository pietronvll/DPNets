##Imports

#Standard Library
from typing import NamedTuple, Tuple
from numbers import Number

#JAX
import jax.scipy
import jax.numpy as jnp
import haiku as hk

#MISC
from einops import einsum
from misc import ln_series_coefficients

class LinalgDecomposition(NamedTuple):
    vals: jnp.ndarray
    vecs: jnp.ndarray

def time_lagged_covariance(time_lagged_data: jnp.ndarray, feature_map: NamedTuple, params: hk.Params) -> jnp.ndarray:
    """Generate time-lagged covariances

    Args:
        time_lagged_data (jnp.ndarray): array of shape [batch_size, num_lagtimes, num_in_features]
        feature_map(NamedTuple): the result of haiku.transform over an haiku model
        params (hk.Params): haiku params to be injected into the feature map
        
    Returns:
        jnp.ndarray: array of shape [num_lagtimes, num_in_features, num_out_features] storing time-lagged covariance matrices.
    """
    featurized_data = feature_map.apply(params=params, x=time_lagged_data)
    inv_dim = featurized_data.shape[0]**-1
    return inv_dim*einsum(featurized_data[:, 0, :], featurized_data, 'pts feats, pts lags feats_lagged -> lags feats feats_lagged')

def randomized_reduced_rank_fit(
        time_lagged_data: jnp.ndarray, 
        feature_map: NamedTuple, 
        params: hk.Params, 
        rng_seed: int, 
        reg: Number,
        rank: int, 
        n_oversamples: int = 5, 
        iterated_power: int = 2
    ) -> LinalgDecomposition:

    input_cov, cross_cov = covariances(time_lagged_data, feature_map, params)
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
        time_lagged_data: jnp.ndarray, 
        feature_map: NamedTuple, 
        params: hk.Params, 
        reg: Number,
        rank: int, 
    ) -> LinalgDecomposition:
    input_cov, cross_cov = covariances(time_lagged_data, feature_map, params)
    input_cov += reg*jnp.eye(input_cov.shape[0], dtype=input_cov.dtype)

    _inv_cov_crosscov = jax.scipy.linalg.solve(input_cov, cross_cov, assume_a='pos') #C_reg^{-1}@T
    svals_sq, Q = jnp.linalg.eig(_inv_cov_crosscov@(cross_cov.T))

    #Ordering and truncating
    sort_perm = jnp.flip(jnp.argsort(svals_sq))
    svals_sq = svals_sq[sort_perm][:rank]
    Q = Q[:, sort_perm][:,:rank]  
    return LinalgDecomposition(svals_sq, Q)

def covariances(
    time_lagged_data: jnp.ndarray, 
    feature_map: NamedTuple, 
    params: hk.Params) -> Tuple:
    cov_data = time_lagged_covariance(time_lagged_data, feature_map, params) #[num_lagtimes, num_in_features, num_out_features]
    input_cov = cov_data[0]
    series_coeffs = ln_series_coefficients(cov_data.shape[0] - 1)
    cross_cov = einsum(cov_data, series_coeffs, "i feats feats_lagged, i -> feats feats_lagged")
    return (input_cov, cross_cov)

def eig(fitted_reducedrank: LinalgDecomposition, time_lagged_data: jnp.ndarray, feature_map: NamedTuple, params: hk.Params) -> LinalgDecomposition:
    _, cross_cov = covariances(time_lagged_data, feature_map, params)
    U = fitted_reducedrank.vecs

    #U@(U.T)@Tw = v w -> (U.T)@T@Uq = vq and w = Uq 
    vals, Q = jnp.linalg.eig((U.T)@(cross_cov@U))
    return LinalgDecomposition(vals, U@Q)

