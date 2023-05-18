from koopnet.typing import JSONNamespace
from models.utils.io import load_json
import logging
import os
import schnetpack
from tqdm import tqdm

def dry_run(configs: JSONNamespace, db_path: os.PathLike):
    data_path = os.path.split(db_path)[0]
    cache_path = os.path.join(data_path, 'cache')
    nb_list_transform = schnetpack.transform.CachedNeighborList(cache_path, schnetpack.transform.MatScipyNeighborList(cutoff=configs.data.cutoff), keep_cache=True)
    in_transforms = [schnetpack.transform.CastTo32(), nb_list_transform]
    dataset = schnetpack.data.ASEAtomsData(str(db_path), transforms=in_transforms)
    logging.info(f"Loaded {len(dataset)} frames from {db_path}.")
    dataloader = schnetpack.data.AtomsLoader(dataset, num_workers=10, persistent_workers=True)
    for _ in tqdm(dataloader, total=len(dataloader)):
        pass

def check_data_exists(configs: JSONNamespace, model_path: os.PathLike): 
    trajectory = configs.data.trajectory
    traj_name = os.path.split(trajectory)[-1].split('.')[0]
    data_path = os.path.join(model_path, 'data/'+traj_name+'.db')
    if not os.path.exists(data_path):  
        raise FileExistsError(f"Data file {data_path} does not exist. Please run `make data` first.")
    else:
        return data_path

if __name__ == "__main__":
    model_path, _ = os.path.split(os.path.dirname(__file__))  
    configs = load_json(os.path.join(model_path, 'configs.json'))
    numeric_level = getattr(logging, configs.misc.logging_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError('Invalid log level: %s' % configs.misc.logging_level.upper())
    logging.basicConfig(level=numeric_level)
    db_path = check_data_exists(configs, model_path)
    dry_run(configs, db_path)
