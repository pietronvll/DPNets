import os
from typing import NamedTuple
from jaxtyping import Float, Array
import jax.numpy as jnp

class Dataset(NamedTuple):
    train: Float[Array, '...']
    test: Float[Array, '...']
    validation: Float[Array, '...']

def scale_dataset(data: Dataset) -> tuple[Dataset, tuple]:
    mean = jnp.mean(data.train, axis=0, keepdims=True)
    std = jnp.std(data.train, axis=0, keepdims=True)
    scaled_train = (data.train - mean)/std
    scaled_test = (data.test - mean)/std
    scaled_validation = (data.validation - mean)/std
    scaled_data = Dataset(scaled_train, scaled_test, scaled_validation)
    return scaled_data, (mean, std)

def unscale_dataset(data: Dataset, scale: tuple) -> Dataset:
    mean, std = scale
    unscaled_train = data.train*std + mean
    unscaled_test = data.test*std + mean
    unscaled_validation = data.validation*std + mean
    unscaled_data = Dataset(unscaled_train, unscaled_test, unscaled_validation)
    return unscaled_data

def load_ala2_data(model_path: os.PathLike, descriptor:str) -> Dataset:
    rel_path = model_path / 'data'
    files = {
        "dihedrals": "alanine-dipeptide-3x250ns-backbone-dihedrals.npz",
        "distances": "alanine-dipeptide-3x250ns-heavy-atom-distances.npz",
        "positions": "alanine-dipeptide-3x250ns-heavy-atom-positions.npz",
    }
    if descriptor not in ['dihedrals', 'distances', 'positions']:
        raise ValueError(f"descriptor must be one of 'dihedrals', 'distances', 'positions'. Got {descriptor}")
    ds = [jnp.load(os.path.join(rel_path, files[descriptor]))[f"arr_{idx}"] for idx in range(3)]
    return Dataset(*ds)
