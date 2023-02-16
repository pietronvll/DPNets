import os
import pickle
from types import SimpleNamespace
from typing import NamedTuple
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array

from tqdm import tqdm
from sklearn.model_selection import train_test_split
from models.MovieLens25M.data_processing import load_ratings, get_yearly_data, make_dataset
from genlearn.estimators import reduced_rank_regression, randomized_reduced_rank_regression, sq_error
from genlearn.io import load_json

class Errors(NamedTuple):
    train: Float[Array, '...']
    test: Float[Array, '...']
    
class Results(NamedTuple):
    configs: SimpleNamespace
    RRR: Errors
    rand_RRR: Errors

def training_loop(X: Float[Array, "n d"], Y:Float[Array, "n d"], configs:SimpleNamespace, key):
    inv_dim = (configs.num_train)**(-1.0)

    X_train, X_test, Y_train, Y_test = tuple(map(jnp.asarray, train_test_split(X, Y, train_size = configs.num_train)))

    input_covariance = inv_dim*(X_train.T)@X_train
    cross_covariance = inv_dim*(X_train.T)@Y_train

    RRR_errs = jnp.zeros((len(configs.ranks), 2), dtype=jnp.float32)
    rand_RRR_errs = jnp.zeros((len(configs.ranks), 2, configs.num_rand_repetitions), dtype=jnp.float32)

    for rank_idx, rank in tqdm(enumerate(configs.ranks), total=len(configs.ranks)):
        RRR_fit = reduced_rank_regression(input_covariance, cross_covariance, tikhonov_reg)
        _, idxs = jax.lax.top_k(RRR_fit.values, rank)
        U = (RRR_fit.vectors)[:, idxs]
        B_RRR = U@((U.T)@cross_covariance)

        RRR_errs = RRR_errs.at[rank_idx, 0].set(sq_error(X_train, Y_train, B_RRR)) 
        RRR_errs = RRR_errs.at[rank_idx, 1].set(sq_error(X_test, Y_test, B_RRR)) 

        for rep_idx in range(configs.num_rand_repetitions):
            key, _k = jax.random.split(key)
            rand_RRR_fit = randomized_reduced_rank_regression(input_covariance, cross_covariance, tikhonov_reg, rank, _k)
            _, idxs = jax.lax.top_k(rand_RRR_fit.values, rank)
            U = (rand_RRR_fit.vectors)[:, idxs]
            B_rand_RRR = U@((U.T)@cross_covariance)
            rand_RRR_errs = rand_RRR_errs.at[rank_idx, 0, rep_idx].set(sq_error(X_train, Y_train, B_rand_RRR))
            rand_RRR_errs = rand_RRR_errs.at[rank_idx, 1, rep_idx].set(sq_error(X_test, Y_test, B_rand_RRR))
    RRR_storage = Errors(RRR_errs[:, 0], RRR_errs[:, 1])
    rand_RRR_storage = Errors(rand_RRR_errs[:, 0, :], rand_RRR_errs[:, 1, :])
    return Results(configs, RRR_storage, rand_RRR_storage)


if __name__ == '__main__':
    cfg_path = os.path.join(os.path.dirname(__file__), 'configs.json')
    configs = load_json(cfg_path)

    tikhonov_reg = configs.tikhonov_reg 

    data_path = os.path.join(os.path.dirname(__file__), 'data/ml-25m/')
    full_data = load_ratings(data_path)
    in_df = get_yearly_data(full_data, configs.in_years.begin, configs.in_years.end)
    out_df = get_yearly_data(full_data, configs.out_years.begin, configs.out_years.end)
    (X, Y), users, movies = make_dataset(in_df, out_df, min_reviews=configs.min_reviews)

    key = jax.random.PRNGKey(0)
    results = training_loop(X, Y, configs, key)
    with open("/home/novelli/genlearn/models/MovieLens25M/results/out.pkl", 'wb') as res_file:
        pickle.dump(results, res_file)