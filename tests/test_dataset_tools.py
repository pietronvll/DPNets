import sys
base_path = "/home/novelli/genlearn/"
sys.path.append(base_path)
from src.genlearn.input_pipeline import time_lagged_rearrange

import numpy as np

NUM_PTS = 100
DUMMY_TRAJ = np.arange(1, NUM_PTS + 1)[:, None]

def test_time_lagged_rearrange():
    for max_lag in range(1, NUM_PTS + 5):
        res = np.asarray(time_lagged_rearrange(DUMMY_TRAJ, max_lag))
        num_lags = res.shape[1]
        assert num_lags == (max_lag + 1)
        
        base_ids = [1]
        while len(base_ids) < res.shape[0]:
            base_ids.append(base_ids[-1] + max_lag)
        base_ids = np.asarray(base_ids)[:, None]

        for lag in range(res.shape[1]):
            assert np.allclose(base_ids + lag, res[:, lag, :])
