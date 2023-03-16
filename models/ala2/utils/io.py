import json
import os
import inspect
import importlib.util
from typing import NamedTuple

from datetime import datetime
from pathlib import Path

from jaxtyping import Float, Array
from koopnet.typing import JsonObj
from koopnet.io import save_haiku_checkpoint, load_haiku_checkpoint, load_json

import jax.numpy as jnp
import haiku as hk

class Dataset(NamedTuple):
    train: Float[Array, '...']
    test: Float[Array, '...']
    validation: Float[Array, '...']

def load_ala2_data(descriptor:str) -> Dataset:
    model_path, _ = os.path.split(os.path.dirname(__file__)) 
    rel_path = os.path.join(model_path, 'data/')
    files = {
        "dihedrals": "alanine-dipeptide-3x250ns-backbone-dihedrals.npz",
        "distances": "alanine-dipeptide-3x250ns-heavy-atom-distances.npz",
        "positions": "alanine-dipeptide-3x250ns-heavy-atom-positions.npz",
    }
    if descriptor not in ['dihedrals', 'distances', 'positions']:
        raise ValueError(f"descriptor must be one of 'dihedrals', 'distances', 'positions'. Got {descriptor}")
    ds = [jnp.load(os.path.join(rel_path, files[descriptor]))[f"arr_{idx}"] for idx in range(3)]
    return Dataset(*ds)

def save_model(params:hk.Params, configs:JsonObj, model, base_path:str) -> None:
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

def load_model(path:str) -> tuple[hk.Params, JsonObj, str]:
    ckpt_file = os.path.join(path, 'params.ckpt')    
    cfg_file = os.path.join(path, 'configs.json')
    model_file = os.path.join(path, 'model.py')

    params = load_haiku_checkpoint(ckpt_file)
    configs = load_json(cfg_file)
    with open(model_file, 'r') as file:
        source = file.read()
    return params, configs, import_module_from_string('model', source)

def lagged_dataset(trajectory: Float[Array, '...'], lagtime: int = 1, num_points: int = -1)-> tuple:
    max_pts = trajectory - lagtime
    return (trajectory[:max_pts], trajectory[lagtime:])
