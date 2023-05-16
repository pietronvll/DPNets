
import logging
import os
import torch
from models.torch_gnn.utils.nn import DeepGraphKernel
from koopnet.torch.DPL import linear_kernel_mean_embedding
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
    in_transforms = [schnetpack.transform.CastTo32(), nb_list_transform, schnetpack.transform.CountNeighbors()]

    dataset = schnetpack.data.ASEAtomsData(str(db_path), transforms=in_transforms)
    logging.info(f"Loaded {len(dataset)} frames from {db_path}.")
    #sampler = StridedSampler(dataset, batch_size = configs.data.prediction_dataset_size, lagtime = configs.data.lagtime, shuffle = False)
    batch_size = 256
    sampler = TimeLaggedSampler(dataset, batch_size = batch_size, lagtime = configs.data.lagtime, shuffle = configs.training.shuffle)
    dataloader = schnetpack.data.AtomsLoader(dataset, batch_sampler=sampler, num_workers=16, persistent_workers=True)
    #Model
    n_atoms = dataset[0][schnetpack.properties.n_atoms].item()
    #Init and loading model checkpoints
    phi_X = []
    phi_Y = []
    idxs_X = []
    idxs_Y = []
    num_neighbors = []
    processed_samples = 0
    while processed_samples < sample_size:
        batch = next(iter(dataloader))        
        processed_samples += batch_size
        # Print progress with carriage return
        print(f'Processed {processed_samples} samples', end='\r')
        with torch.no_grad():
            _feats = model(batch)
            list_neigs = _feats[schnetpack.properties.n_nbh]
            for neigs in list_neigs:
                num_neighbors.append(neigs)
            features = _feats['scalar_representation']
            phi = features.reshape(batch_size*2, n_atoms, configs.network.n_final_features)
            phi_kme = linear_kernel_mean_embedding(phi)
            phi_X.append(phi_kme[::2])
            phi_Y.append(phi_kme[1::2])
            idxs_X.append(batch['_idx'][::2])
            idxs_Y.append(batch['_idx'][1::2])
    print(f'Average number of neighbors is {sum(num_neighbors)/len(num_neighbors):.0f}')
    phi_X = torch.cat(phi_X, dim=0)
    phi_Y = torch.cat(phi_Y, dim=0)
    idxs_X = torch.cat(idxs_X, dim=0)
    idxs_Y = torch.cat(idxs_Y, dim=0)
    return model, (idxs_X[:sample_size], idxs_Y[:sample_size]), (phi_X[:sample_size], phi_Y[:sample_size])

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

