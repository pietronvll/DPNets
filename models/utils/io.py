import os
import json
from models.utils.typing import JSONNamespace

import jax.numpy as jnp
import jax

def load_json(path:os.PathLike) -> JSONNamespace:
    "A simple utility to parse json files to Python objects accessible via dot notation"
    with open(path, "r") as json_file:
        x = json.load(json_file, object_hook=lambda x: JSONNamespace(**x))
    return x