from pathlib import Path
import jax.numpy as jnp
import numpy as np

def load_data(model_path: Path, split = 'train') -> dict:
    with np.load(model_path / 'data/cylinder2d_remesh.npz') as f:
        data = {k: jnp.asarray(v) for k, v in f.items()}
    return data

def merge_channels(data_dict, split = 'train', subsample: int = 1) -> jnp.ndarray:
    channels = [data_dict[key][:,:, None, :] for key in ['U', 'V', 'P', 'C']]
    channels = jnp.concatenate(channels, axis = 2).transpose((3, 0, 1, 2)) # BHWC
    channels = channels[:, ::subsample, ::subsample, :]
    #Standardize each channel independently
    mean = channels.mean(axis = (0, 1, 2), keepdims = True)
    std = channels.std(axis = (0, 1, 2), keepdims = True)
    channels = (channels - mean)/std
    if split == 'train':
        return channels[:160], (mean, std)
    elif split == 'test':
        return channels[160:], (mean, std)
    else:
        raise ValueError(f"Unknown split {split}")
