
import logging
import os
import torch
from models.torch_gnn.utils.nn import DeepGraphKernel
from models.torch_gnn.utils.misc import linear_kernel_mean_embedding
from models.torch_gnn.utils.io import TimeLaggedSampler
from models.torch_gnn.scripts.train import check_data_exists
from kooplearn.torch.typing import LinalgDecomposition
import schnetpack

def prepare_koopman_fit(model_path, ckpt_path,  sample_size):
    model = DeepGraphKernel.load_from_checkpoint(ckpt_path)
    model.eval()
    logging.info(f"Successfully restored model from {ckpt_path}.")
    configs = model.configs

    db_path = check_data_exists(configs, model_path)
    data_path = os.path.split(db_path)[0]
    cache_path = os.path.join(data_path, 'cache')
    nb_list_transform = schnetpack.transform.CachedNeighborList(cache_path, schnetpack.transform.MatScipyNeighborList(cutoff=configs.data.cutoff), keep_cache=True)
    in_transforms = [schnetpack.transform.CastTo32(), nb_list_transform]

    dataset = schnetpack.data.ASEAtomsData(str(db_path), transforms=in_transforms)
    logging.info(f"Loaded {len(dataset)} frames from {db_path}.")
    #sampler = StridedSampler(dataset, batch_size = configs.data.prediction_dataset_size, lagtime = configs.data.lagtime, shuffle = False)
    sampler = TimeLaggedSampler(dataset, batch_size = sample_size, lagtime = configs.data.lagtime, shuffle = configs.training.shuffle)
    dataloader = schnetpack.data.AtomsLoader(dataset, batch_sampler=sampler, num_workers=16, persistent_workers=True)
    #Model
    n_atoms = dataset[0][schnetpack.properties.n_atoms].item()
    #Init and loading model checkpoints
    batch = next(iter(dataloader))
    with torch.no_grad():
        features = model(batch)['scalar_representation']
        phi = features.reshape(sample_size*2, n_atoms, configs.network.n_final_features)
        phi_kme = linear_kernel_mean_embedding(phi)
        phi_X = phi_kme[::2]
        phi_Y = phi_kme[1::2]
  
    return model, batch, (phi_X, phi_Y)

def implied_timescales(eigvals, lagtime):
    return -lagtime/(torch.log(torch.abs(eigvals)))

def sort_eigensystem(evd:LinalgDecomposition):
    idx = torch.argsort(evd.values.abs(), descending=True)
    sorted_evd = LinalgDecomposition(evd.values[idx], evd.vectors[:, idx])
    return sorted_evd

def pprint_evd(estimators:dict, lagtime):
    dt0 = 0.2 #ns
    dt = dt0*lagtime
    min_rank = min([len(evd.values) for evd in estimators.values()])
    #Print a table with eigenvalues and implied timescales for the PCR and RRR estimators
    print('Eigenvalues and implied timescales for the PCR and RRR estimators')
    print('--------------------------------------------------------------')
    print('Estimator\tEigenvalue\tImplied timescale (ns)')
    print('--------------------------------------------------------------')
    for i in range(min_rank):
        for acronym in estimators.keys():
            _evd = estimators[acronym]
            _evd = sort_eigensystem(_evd)
            print(f'{acronym}\t\t{_evd.values[i]:.2e}\t\t{implied_timescales(_evd.values, dt)[i]:.2e}')
        print('--------------------------------------------------------------')

