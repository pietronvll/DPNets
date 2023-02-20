import json
import os
import sys
import inspect
import importlib.util

from datetime import datetime
from pathlib import Path

from jaxtyping import Float, Array
from genlearn.typing import JsonNameSpace
from models.ala2.types import ML_Datasets, ALA2_data
from genlearn.io import save_haiku_checkpoint, load_haiku_checkpoint, load_json

import jax.numpy as jnp
import haiku as hk

def load_ala2_dataset() -> ML_Datasets:
    rel_path = os.path.join(os.path.dirname(__file__), 'data/')
    files = {
        "dihedrals": "alanine-dipeptide-3x250ns-backbone-dihedrals.npz",
        "distances": "alanine-dipeptide-3x250ns-heavy-atom-distances.npz",
        "positions": "alanine-dipeptide-3x250ns-heavy-atom-positions.npz",
    }
    array_names = [f"arr_{idx}" for idx in range(3)]
    tmp_traj = []
    for aname in array_names:
        _ala2 = ALA2_data(
            dihedrals = jnp.load(os.path.join(rel_path, files["dihedrals"]))[aname],
            distances = jnp.load(os.path.join(rel_path, files["distances"]))[aname],
            positions = jnp.load(os.path.join(rel_path, files["positions"]))[aname],
        )
        tmp_traj.append(_ala2)
    return ML_Datasets(tmp_traj[0], tmp_traj[1], tmp_traj[2])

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

def lagged_dataset(trajectory: Float[Array, '...'], lagtime: int = 1, num_points: int = -1)-> tuple:
    _t = trajectory[::lagtime]
    if num_points < 0: #return all
        return (_t[:-1], _t[1:])
    else:
        return (_t[:-1][:num_points], _t[1:][:num_points])