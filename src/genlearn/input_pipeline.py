#Data loading and transformation
"""
Needed features:

- Data transformations (e.g. standardizing, but also common MD transformations such as alignment)
- Windowing
- Batching and data loading (check wether using TF or PyTorch dataloaders)
"""

#Imports

import numpy as np
import jax.numpy as jnp
import sklearn.preprocessing #use the functions scale or robust_scale to standardize
from torch.utils import data
import einops

#Time lagged data rearranging
def time_lagged_rearrange(data: np.ndarray, max_lag: int) -> jnp.ndarray:
    """_summary_

    Args:
        data (np.ndarray): A trajectory of shape [num_points, num_features]
        max_lag (int): Maximum time lag to evaluate

    Returns:
        np.ndarray: A rearranged dataset of shape [num_pts, max_lag + 1, num_features]. If we let x_i(0) := [i, 0, ...] one has x_i(t) := [i, t, ...]
    """
    assert max_lag <= data.shape[0], f"max_lag = {max_lag}, but the maximum possible lag for this trajectory is {data.shape[0]}"
    max_idx = data.shape[0] - 1
    N = max_idx//max_lag
    base_ids = np.arange(N, dtype=int)*max_lag
    rearranged_data = np.zeros((max_lag + 1, base_ids.shape[0], data.shape[1]), dtype=data.dtype)
    for i in range(max_lag + 1):
        ids = base_ids + i
        rearranged_data[i] = data[ids]
    return einops.rearrange(rearranged_data, "lags points feats -> points lags feats")

class TimeLaggedDataset(data.Dataset):
    def __init__(self, data: np.ndarray, max_lag: int = 1, scale: bool = True):
        super().__init__()
        if scale:
            data = sklearn.preprocessing.robust_scale(data)
        self._time_lagged_data = time_lagged_rearrange(data, max_lag)        
        self._data_len = self._time_lagged_data.shape[0]

    def __getitem__(self, index):
        return self._time_lagged_data[index]

    def __len__(self):
        return self._data_len

def collate_fn(batch):
    if isinstance(batch[0], jnp.ndarray):
        return jnp.stack(batch)
    elif isinstance(batch[0], (tuple, list)):
        return type(batch[0])(collate_fn(samples) for samples in zip(*batch))
    else:
        return jnp.asarray(batch)