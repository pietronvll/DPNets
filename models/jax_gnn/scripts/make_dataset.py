import MDAnalysis as mda
import numpy as np
import os
import shutil
from warnings import warn
from tqdm import tqdm
from models.utils.io import load_json

def process_trajectory(topology: str, trajectory: str, cutoff: float, path: str):
    u = mda.Universe(topology, trajectory)
    senders_receivers = []
    edges = []
    for ts in tqdm(u.trajectory, total=u.trajectory.n_frames, desc='Precomputing Graph Representation'):
        p, d = mda.lib.distances.self_capped_distance(
        ts.positions, cutoff, box=ts.dimensions
        )
        _senders_receivers = np.concatenate([p, p[:,[1,0]]], axis=0)
        _edges = np.concatenate([d, d], axis=0)
        senders_receivers.append(_senders_receivers)
        edges.append(_edges)
        
    np.savez(os.path.join(path, 'senders_receivers.npz'), *senders_receivers)
    np.savez(os.path.join(path, 'edges.npz'), *edges)
    np.save(os.path.join(path, 'nodes.npy'), u.atoms.types)
    
if __name__ == "__main__":
    model_path, _ = os.path.split(os.path.dirname(__file__))  
    configs = load_json(os.path.join(model_path, 'configs.json'))
    data_path = os.path.join(model_path, 'data/')
    if not os.path.exists(data_path):  
        os.makedirs(data_path)
    else:
        warn("Warning: data folder already exists. Removing it and downloading new data.")
        shutil.rmtree(data_path)
        #Remove existing files
    process_trajectory(configs.data.topology, configs.data.trajectory, configs.data.cutoff, data_path)
    