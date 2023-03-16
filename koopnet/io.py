from types import SimpleNamespace
from koopnet.typing import JsonObj
import json
import h5py
import haiku as hk
import pickle
import jax.numpy as jnp
import jax

def save_haiku_checkpoint(params:hk.Params, path:str):
    with open(path, 'wb') as fp:
        pickle.dump(params, fp)

def load_haiku_checkpoint(path:str) -> hk.Params:
    with open(path, 'rb') as fp:
        return pickle.load(fp)

def load_h5(path: str, backend: str = 'numpy') -> SimpleNamespace:
    "A simple utility to parse h5 files to Python objects accessible via dot notation"
    if backend == 'numpy':
        import numpy as np
        parse_fun = np.asarray
    elif backend == 'jax':
        import jax.numpy as jnp
        parse_fun = jnp.asarray
    elif backend == 'torch':
        import torch
        parse_fun = torch.as_tensor
    else:
        raise ValueError(f"Accepted backends are 'numpy', 'jax' and 'torch', but '{backend}' was provided instead")
    def parse_h5(h5_file):
        x = SimpleNamespace()
        _ = [setattr(x, k, parse_h5(v) if isinstance(v, h5py.Group) else parse_fun(v)) for k, v in h5_file.items()]
        return x
    return parse_h5(h5py.File(path, 'r'))

def load_json(path:str) -> JsonObj:
    "A simple utility to parse json files to Python objects accessible via dot notation"
    with open(path, "r") as json_file:
        x = json.load(json_file, object_hook=lambda x: JsonObj(**x))
    return x

def batch_iterator(num_samples:int, num_batches:int, shuffle:bool=False, key=None):
    idxs = jnp.arange(num_samples)
    if shuffle:
        idxs = jax.random.permutation(key, idxs)
    for i in range(num_samples // num_batches):
        yield idxs[num_batches*i:num_batches*(i+1)]