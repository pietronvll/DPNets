from pathlib import Path
import pandas as pd
import jax.numpy as jnp
from jaxtyping import Float, Array

def load_data(model_path: Path, split = 'train', remove_times: bool = True) -> tuple[Float[Array, 'n'], dict]:
    data_file = model_path / 'data' / '100k.h5'
    with pd.HDFStore(data_file) as storedata:
        if remove_times:
            data = jnp.asarray(storedata['data']['positions'].to_numpy())[:, None]
        else:
            data = jnp.asarray(storedata['data'].to_numpy())
        metadata = storedata.get_storer('data').attrs.metadata
    train_idx = jnp.arange(0, 70000)
    eval_idx = jnp.arange(70000, 80000)
    test_idx = jnp.arange(80000, 100000)
    if split == 'train':
        return data[train_idx], metadata
    elif split == 'val':
        return data[eval_idx], metadata
    elif split == 'test':
        return data[test_idx], metadata
    else:
        raise ValueError(f"split must be one of ['train', 'val', 'test'], got {split}")