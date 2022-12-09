import sys
base_path = "/home/novelli/genlearn/"
sys.path.append(base_path)
from src.genlearn.input_pipeline import time_lagged_rearrange
from src.genlearn.estimators import time_lagged_covariance

import numpy as np
import jax.numpy as jnp

import jax
import haiku as hk

CPU = jax.devices('cpu')[0]

NUM_PTS = 100
DUMMY_TRAJ = np.arange(1, NUM_PTS + 1)[:, None]

def test_time_lagged_rearrange():
    for max_lag in range(1, NUM_PTS):
        res = time_lagged_rearrange(DUMMY_TRAJ, max_lag)
        num_lags = res.shape[1]
        assert num_lags == (max_lag + 1)
        assert res.ndim == 3
        
        base_ids = [1]
        while len(base_ids) < res.shape[0]:
            base_ids.append(base_ids[-1] + max_lag)
        base_ids = np.asarray(base_ids)[:, None]

        for lag in range(res.shape[1]):
        
            assert np.max(np.abs((base_ids + lag) - res[:, lag, :])) == 0

def test_lin_cross_covariance():
    with jax.default_device(CPU):
        for max_lag in range(1, NUM_PTS):
            def _identity(x):
                return x
            feature_map = hk.without_apply_rng(hk.transform(_identity))
            
            res = time_lagged_rearrange(DUMMY_TRAJ, max_lag)
            lin_covariances = time_lagged_covariance(jnp.asarray(res), feature_map, {})
            dim_inv_sqrt = res.shape[0]**(-0.5)
            for lag in range(res.shape[1]):
                cumbersome_cov = ((dim_inv_sqrt*res[:,0,:]).T)@(dim_inv_sqrt*res[:, lag, :])
                assert jnp.allclose(lin_covariances[lag], cumbersome_cov) == True
