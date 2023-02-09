import os
import jax
import jax.numpy as jnp

from tqdm import tqdm

from models.MovieLens25M.data_processing import load_ratings, get_yearly_data, make_dataset
from genlearn.estimators import reduced_rank_regression, randomized_reduced_rank_regression, sq_error
from genlearn.io import load_json



if __name__ == '__main__':
    cfg_path = os.path.join(os.path.dirname(__file__), 'configs.json')
    configs = load_json(cfg_path)

    tikhonov_reg = configs.tikhonov_reg 

    data_path = os.path.join(os.path.dirname(__file__), 'data/ml-25m/')
    full_data = load_ratings(data_path)
    in_df = get_yearly_data(full_data, configs.in_years.begin, configs.in_years.end)
    out_df = get_yearly_data(full_data, configs.out_years.begin, configs.out_years.end)
    (X, Y), users, movies = make_dataset(in_df, out_df, min_reviews=configs.min_reviews)
    X = jnp.asarray(X)
    Y = jnp.asarray(Y)

    num_train = configs.num_train
    inv_dim = num_train**(-1.0)
    X_train, Y_train = X[:num_train], Y[:num_train]
    X_test, Y_test = X[num_train:], Y[num_train:]

    input_covariance = inv_dim*(X_train.T)@X_train
    cross_covariance = inv_dim*(X_train.T)@Y_train

    key = jax.random.PRNGKey(0)

    R3_errors = jnp.zeros((len(configs.ranks),), dtype=jnp.float32)
    R4_errors_means = jnp.zeros_like(R3_errors)
    R4_errors_stds = jnp.zeros_like(R3_errors)
    for rank_idx, rank in tqdm(enumerate(configs.ranks), total=len(configs.ranks)):
        R3_estim = reduced_rank_regression(input_covariance, cross_covariance, tikhonov_reg)
        _, idxs = jax.lax.top_k(R3_estim.values, rank)
        U = (R3_estim.vectors)[:, idxs]
        B_R3 = U@((U.T)@cross_covariance)
        
        _R4_tmp = jnp.zeros((configs.num_rand_repetitions, ), dtype=jnp.float32)
        for rep_idx in range(configs.num_rand_repetitions):
            key, _k = jax.random.split(key)
            R4_estim = randomized_reduced_rank_regression(input_covariance, cross_covariance, tikhonov_reg, rank, _k)
            _, idxs = jax.lax.top_k(R4_estim.values, rank)
            U = (R4_estim.vectors)[:, idxs]
            B_R3 = U@((U.T)@cross_covariance)
            _R4_tmp = _R4_tmp.at[rep_idx].set(sq_error(X_train, Y_train, B_R3))

        R3_errors = R3_errors.at[rank_idx].set(sq_error(X_train, Y_train, B_R3))    
        R4_errors_means = R4_errors_means.at[rank_idx].set(_R4_tmp.mean())
        R4_errors_stds = R4_errors_stds.at[rank_idx].set(_R4_tmp.std())
    jnp.save('/home/novelli/genlearn/models/MovieLens25M/results/R3_errors.npy', R3_errors)
    jnp.save('/home/novelli/genlearn/models/MovieLens25M/results/R4_errors_means.npy', R4_errors_means)
    jnp.save('/home/novelli/genlearn/models/MovieLens25M/results/R4_errors_stds.npy', R4_errors_stds)


        

