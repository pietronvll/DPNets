import os
from typing import NamedTuple
from jaxtyping import Float, Array
import jax
import jax.numpy as jnp
from tqdm import tqdm
from genlearn.estimators import reduced_rank_regression, randomized_reduced_rank_regression, sq_error
from genlearn.io import load_json

CONFIGS_PATH = os.path.join(os.path.dirname(__file__), 'configs.json')
configs = load_json(CONFIGS_PATH)

class dataset(NamedTuple):
    X: Float[Array, "n p"]
    Y: Float[Array, "n q"]

#Adapted from http://github.com/IPL-UV/jaxkern
@jax.jit
def distmat(x: Float[Array, "n"], y: Float[Array, "m"]) -> Float[Array, "n m"]:
    """distance matrix"""
    return jax.vmap(lambda x1: jax.vmap(lambda y1: jnp.abs(x1 - y1))(y))(x)

def make_input_covariance(num_predictors: int, correlation_parameter: float) -> Float[Array, "p p"]:
    _idxs = jnp.arange(num_predictors)
    _D = distmat(_idxs, _idxs)
    return jnp.power(correlation_parameter, _D)

def make_coefficient_matrix(num_predictors: int, num_responses: int, key, model_id: int) -> Float[Array, "p q"]:
    B = jax.random.normal(key, shape=(num_predictors, num_responses))
    U, _, V_H = jnp.linalg.svd(B, full_matrices=True)
    if model_id == 1:
        num_svals = min(num_predictors, num_responses)
        _id = 0
        S = jnp.zeros_like(B)
        while _id < 0.5*num_svals:
            S = S.at[_id,_id].set(2.0)
            _id = _id + 1
    elif model_id == 2:
        S = jnp.eye(num_predictors, num_responses)
    elif model_id == 3:
        S = jnp.zeros_like(B)
        S = S.at[0,0].set(5.0)
    else:
        raise ValueError(f"Accepted model_id are [1, 2, 3], according to Mukherjee and Zhu (2001), but model_id = {model_id} was provided.")
    return U@(S@V_H)

def model_error(model: Float[Array, "p q"], estimation: Float[Array, "p q"], input_covariance: Float[Array, "p p"]) -> float:
    delta = model - estimation
    E = (delta.T)@(input_covariance@delta)
    return jnp.trace(E)

def make_dataset(num_points: int, coefficient_matrix: Float[Array, "p q"], input_covariance: Float[Array, "p p"], key) -> dataset:
    num_predictors = coefficient_matrix.shape[0]
    X = jax.random.multivariate_normal(key, jnp.zeros((num_predictors,)), input_covariance, shape=(num_points,))
    Y = X@coefficient_matrix
    return dataset(X, Y)

if __name__ == "__main__":
    num_predictors = configs.model.num_predictors
    num_responses = configs.model.num_responses
    n = configs.statistics.num_training_samples
    inv_n = n**(-1.0)
    tikhonov_reg = configs.model.tikhonov_reg
    rank = configs.model.rank
    key = jax.random.PRNGKey(0)
    for rho in configs.model.correlation_parameter:
        input_covariance = make_input_covariance(num_predictors)
        for exp_id in range(configs.statistics.num_independent_experiments):
            key, _k = jax.random.split(key)
            coefficient_matrix = make_coefficient_matrix(num_predictors, num_responses, _k, configs.model.id)
            key, _k = jax.random.split(key)
            ds = make_dataset(n, coefficient_matrix, input_covariance, _k)
            
            E_input_cov = inv_n*((ds.X.T)@(ds.X))
            E_x_cov = inv_n*((ds.X.T)@(ds.Y))

            R3_fit = reduced_rank_regression(E_input_cov, E_x_cov, tikhonov_reg)
            
            key, _k = jax.random.split(key)
            R4_fit = randomized_reduced_rank_regression(E_input_cov, E_x_cov, tikhonov_reg, rank, _k)