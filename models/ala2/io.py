from models.ala2.types import ML_Datasets, ALA2_data
from genlearn.io import save_haiku_checkpoint
from datetime import datetime
import os
import jax.numpy as jnp
from jaxtyping import Float, Array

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

def 
    timestamp = datetime.now().strftime("%H%M_%-d_%-m_%-y")

    file_name = estimator_acronym + "R_" + timestamp + ".pkl"

def lagged_dataset(trajectory: Float[Array, '...'], lagtime: int = 1, num_points: int = -1)-> tuple:
    _t = trajectory[::lagtime]
    if num_points < 0: #return all
        return (_t[:-1], _t[1:])
    else:
        return (_t[:-1][:num_points], _t[1:][:num_points])