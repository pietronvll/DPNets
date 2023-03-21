import json
import os
import inspect
import importlib.util

from pathlib import Path
import functools
from multiprocessing.pool import Pool

from jaxtyping import Float, Array
from koopnet.typing import JsonObj
from koopnet.io import save_haiku_checkpoint, load_haiku_checkpoint, load_json, batch_iterator

import jax
import jax.numpy as jnp
import numpy as np
import jraph
import h5py
import MDAnalysis as mda
from MDAnalysis.analysis.distances import self_distance_array
from tqdm import tqdm

def h5_trajectory_dataloader(h5_dataset: h5py.Dataset, batch_size: int, lagtime:int = 1, shuffle:bool = False, key = None) -> Float[Array, '...']:
    num_samples = h5_dataset.shape[0] - lagtime
    idxs = jnp.arange(num_samples)
    if shuffle:
        idxs = jax.random.permutation(key, idxs)
    for i in range(num_samples // batch_size):
        batch_idxs = idxs[batch_size*i:batch_size*(i+1)]
        yield jnp.asarray(h5_dataset[batch_idxs]), jnp.asarray(h5_dataset[batch_idxs + lagtime])

def standardize_distances(distances: Float[np.ndarray, 'n d']) -> Float[np.ndarray, 'n d']:
    distances -= distances.mean(axis=0)
    distances /= distances.std(axis=0)
    return distances

def radius_graph(coords, cutoff = 1.0, box = None):
    p, d = mda.lib.distances.self_capped_distance(coords, cutoff, box= box)
    #Make the graph undirected
    _senders_receivers = np.concatenate([p, p[:,[1,0]]], axis=0)
    _edges = np.concatenate([d, d], axis=0)
    return _senders_receivers, np.expand_dims(_edges, axis = 1)

def trajectory_to_graphs_list(topology: str, trajectory: str, cutoff: float, chunksize = 2048):
    u = mda.Universe(topology, trajectory)
    timeseries = u.trajectory.timeseries(order='fac')
    node_features = np.expand_dims(u.atoms.masses, axis=1)
    num_nodes = np.asarray([node_features.shape[0]])
    graphs = []
   
    with Pool() as pool:
        for res in tqdm(
            pool.imap(functools.partial(radius_graph, cutoff=cutoff, box=u.trajectory.dimensions), timeseries, chunksize=chunksize), 
            total=u.trajectory.n_frames, 
            desc= f'Computing Graph Representation with cutoff {cutoff:.2f}', 
            leave=False
            ):
            _sr = res[0]
            edges = res[1]
            graph = jraph.GraphsTuple(
                n_node = num_nodes,
                n_edge = np.asarray([edges.shape[0]]),
                nodes = node_features,
                edges = edges,
                senders = _sr[:,0],
                receivers = _sr[:,1],
                globals = None
            )
            graphs.append(graph)
    return graphs

def graph_dataloader(graphs: list[jraph.GraphsTuple], batch_size: int, lagtime:int = 1, shuffle:bool = False, key = None) -> Float[Array, '...']:
    num_samples = len(graphs) - lagtime
    _iterator = batch_iterator(num_samples, batch_size, shuffle=shuffle, key=key)
    for batch_idxs in _iterator:
        batch_in = [graphs[idx] for idx in batch_idxs]
        batch_out = [graphs[idx + lagtime] for idx in batch_idxs]

        yield jraph.batch(batch_in), jraph.batch(batch_out)

def heavy_atom_distance_series(toplogy: str, trajectory: str, standardize:bool = True) -> tuple[Float[np.ndarray, 'a ts 3'], Float[np.ndarray, '6']]:
    u = mda.Universe(toplogy, trajectory)
    heavy_atoms = u.select_atoms('not name H*')
    timeseries = u.trajectory.timeseries(heavy_atoms)
    num_samples = timeseries.shape[1]
    num_atoms = timeseries.shape[0]
    num_distances = num_atoms * (num_atoms - 1) // 2
    distances = np.zeros((num_samples, num_distances))
    for idx in tqdm(range(num_samples), desc='Precomputing distances'):
        self_distance_array(timeseries[:, idx, :], box = u.dimensions, result = distances[idx])
    if standardize:
        distances = standardize_distances(distances)
    return distances

def mdanalysis_dataloader(distances:Float[np.ndarray, 'n d'], batch_size: int, lagtime:int = 1, shuffle:bool = False, key = None) -> Float[Array, '...']:
    num_samples = distances.shape[0] - lagtime
    idxs = jnp.arange(num_samples)
    if shuffle:
        idxs = jax.random.permutation(key, idxs)
    for i in range(num_samples // batch_size):
        batch_idxs = idxs[batch_size*i:batch_size*(i+1)]
        yield distances[batch_idxs], distances[batch_idxs + lagtime]

def save_model(params:hk.Params, configs:JsonObj, model, base_path:str) -> None:
    path = os.path.join(base_path, 'model')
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

def load_model(path:str) -> tuple[hk.Params, JsonObj, str]:
    ckpt_file = os.path.join(path, 'params.ckpt')    
    cfg_file = os.path.join(path, 'configs.json')
    model_file = os.path.join(path, 'model.py')

    params = load_haiku_checkpoint(ckpt_file)
    configs = load_json(cfg_file)
    with open(model_file, 'r') as file:
        source = file.read()
    return params, configs, import_module_from_string('model', source)
