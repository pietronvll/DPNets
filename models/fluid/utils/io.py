from pathlib import Path
import jax.numpy as jnp
import numpy as np

def load_data(model_path: Path) -> dict:
    with np.load(model_path / 'data/cylinder2d_remesh.npz') as f:
        data = {k: jnp.asarray(v) for k, v in f.items()}
        channels = [data[key][:,:, None, :] for key in ['U', 'V', 'P', 'C']]
        channels = jnp.concatenate(channels, axis = 2)
    return data

def merge_channels(dict) -> jnp.ndarray:
    channels = [dict[key][:,:, None, :] for key in ['U', 'V', 'P', 'C']]
    channels = jnp.concatenate(channels, axis = 2).transpose((3, 0, 1, 2))
    return channels # BHWC