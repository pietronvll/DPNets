from ase import Atoms
from ase.formula import Formula
import MDAnalysis as mda
from tqdm import tqdm
import os
import shutil
from koopnet.io import load_json
from koopnet.typing import JsonObj
import logging
from schnetpack.data import ASEAtomsData

def trajectory_to_ase_atoms(configs:JsonObj, data_path:str):
    topology = configs.data.topology
    trajectory = configs.data.trajectory
    traj_name = os.path.split(trajectory)[-1].split('.')[0]
    u = mda.Universe(topology, trajectory)
    atoms_list = []
    for ts in tqdm(u.trajectory, total=len(u.trajectory), desc=f"Parsing DCD file to ASE atoms"):
        atoms = Atoms(
            Formula().from_list(u.atoms.elements),
            positions=ts.positions,
            cell = ts.dimensions[:3],
            pbc = True,
            masses = u.atoms.masses   
        )
        atoms_list.append(atoms)
    ase_db = ASEAtomsData.create(os.path.join(data_path, f'{traj_name}.db'), distance_unit='Ang', property_unit_dict = {})
    logging.info("Adding systems to ASE database")
    ase_db.add_systems([{}]*len(atoms_list), atoms_list=atoms_list)

if __name__ == "__main__":
    model_path, _ = os.path.split(os.path.dirname(__file__))  
    configs = load_json(os.path.join(model_path, 'configs.json'))
    numeric_level = getattr(logging, configs.misc.logging_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError('Invalid log level: %s' % configs.misc.logging_level.upper())
    logging.basicConfig(level=numeric_level)
    data_path = os.path.join(model_path, 'data/')
    if not os.path.exists(data_path):  
        os.makedirs(data_path)
    trajectory_to_ase_atoms(configs, data_path)
    