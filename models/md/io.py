import json
import os
import inspect
import importlib.util

from datetime import datetime
from pathlib import Path

from jaxtyping import Float, Array
from genlearn.typing import JsonNameSpace
from genlearn.io import save_haiku_checkpoint, load_haiku_checkpoint, load_json

import jax
import jax.numpy as jnp
import numpy as np
import haiku as hk
import h5py
import MDAnalysis as mda
from MDAnalysis.analysis.distances import self_distance_array

def h5_trajectory_dataloader(h5_dataset: h5py.Dataset, batch_size: int, lagtime:int = 1, shuffle:bool = False, key = None) -> Float[Array, '...']:
    num_samples = h5_dataset.shape[0] - lagtime
    idxs = jnp.arange(num_samples)
    if shuffle:
        idxs = jax.random.permutation(key, idxs)
    for i in range(num_samples // batch_size):
        batch_idxs = idxs[batch_size*i:batch_size*(i+1)]
        yield jnp.asarray(h5_dataset[batch_idxs]), jnp.asarray(h5_dataset[batch_idxs + lagtime])

def heavy_atom_distance_series(toplogy: str, trajectory: str) -> tuple[Float[np.ndarray, 'a ts 3'], Float[np.ndarray, '6']]:
    u = mda.Universe(toplogy, trajectory)
    heavy_atoms = u.select_atoms('not name H*')
    return u.trajectory.timeseries(heavy_atoms), u.dimensions

def mdanalysis_dataloader(timeseries:Float[np.ndarray, 'a ts 3'], box:Float[np.ndarray, '6'], batch_size: int, lagtime:int = 1, shuffle:bool = False, key = None) -> Float[Array, '...']:
    num_samples = timeseries.shape[1] - lagtime
    num_atoms = timeseries.shape[0]
    idxs = jnp.arange(num_samples)
    if shuffle:
        idxs = jax.random.permutation(key, idxs)
    for i in range(num_samples // batch_size):
        batch_idxs = idxs[batch_size*i:batch_size*(i+1)]
        num_distances = num_atoms * (num_atoms - 1) // 2
        dist_X = np.zeros((batch_size, num_distances))
        dist_Y = np.zeros((batch_size, num_distances))
        for idx, j in enumerate(batch_idxs):
            self_distance_array(timeseries[:, j, :], box=box, result = dist_X[idx])
            self_distance_array(timeseries[:, j + lagtime, :], box=box, result = dist_Y[idx])
        yield jnp.asarray(dist_X), jnp.asarray(dist_Y)

def save_model(params:hk.Params, configs:JsonNameSpace, model, base_path:str) -> None:
    timestamp = datetime.now().strftime("%H%M_%-d%b%-y")
    path = os.path.join(base_path, timestamp)
    Path(path).mkdir(parents=True, exist_ok=True)

    ckpt_file = os.path.join(path, 'params.ckpt')    
    cfg_file = os.path.join(path, 'configs.json')
    model_file = os.path.join(path, 'model.py')
    
    save_haiku_checkpoint(params, ckpt_file)
    with open(cfg_file, 'w') as outfile:
        json.dump(json.loads(configs.to_json_str()), outfile)
    with open(model_file, 'w') as outfile:
        outfile.write(inspect.getsource(model))

def import_module_from_string(name: str, source: str):
  """
  From https://stackoverflow.com/questions/5362771/how-to-load-a-module-from-code-in-a-string.
  Import module from source string.
  Example use:
  import_module_from_string("m", "f = lambda: print('hello')")
  m.f()
  """
  spec = importlib.util.spec_from_loader(name, loader=None)
  module = importlib.util.module_from_spec(spec)
  exec(source, module.__dict__)
  return module

def load_model(path:str) -> tuple[hk.Params, JsonNameSpace, str]:
    ckpt_file = os.path.join(path, 'params.ckpt')    
    cfg_file = os.path.join(path, 'configs.json')
    model_file = os.path.join(path, 'model.py')

    params = load_haiku_checkpoint(ckpt_file)
    configs = load_json(cfg_file)
    with open(model_file, 'r') as file:
        source = file.read()
    return params, configs, import_module_from_string('model', source)
