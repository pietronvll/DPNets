from pathlib import Path
import jax.numpy as jnp
import numpy as np

def load_data(model_path: Path, split = 'train') -> dict:
    with np.load(model_path / 'data/cylinder2d_remesh.npz') as f:
        data = {k: jnp.asarray(v) for k, v in f.items()}
    return data
def merge_channels(data_dict, split = 'train') -> jnp.ndarray:
    channels = [data_dict[key][:,:, None, :] for key in ['U', 'V', 'P', 'C']]
    channels = jnp.concatenate(channels, axis = 2).transpose((3, 0, 1, 2)) # BHWC
    if split == 'train':
        return channels[:160]
    elif split == 'test':
        return channels[160:]
    else:
        raise ValueError(f"Unknown split {split}")
