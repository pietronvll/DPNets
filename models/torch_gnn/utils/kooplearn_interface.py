import torch
from torch.nn import Module
import schnetpack
import logging
from models.torch_gnn.utils.io import StridedSampler, TimeLaggedSampler
from models.torch_gnn.utils.misc import memory_limited_gaussian_mean_embedding_kernel
from models.torch_gnn.utils.nn import DeepGraphKernel

class TorchGaussianMMD(Module):
    def __init__(self, sigma: float = 1.0):
        super().__init__()
        self.sigma = sigma
    def forward(self, X, Y=None, backend='numpy'):
        """
            Calculations are performed by pytorch, but if backend == 'numpy', numpy arrays are returned for consistency. 
            If backend == 'keops', an instance of a scipy linearoperator is returned instead.
        """
        if Y is None:
            Y = X
        if not (torch.is_tensor(X) and torch.is_tensor(Y)):
            X = torch.tensor(X, device='cpu')
            Y = torch.tensor(Y, device='cpu')
        with torch.no_grad():
            K = memory_limited_gaussian_mean_embedding_kernel(X, Y, sigma=self.sigma)
        if backend == 'numpy':
            return self.__to_numpy__(K)
        else:
            raise ValueError("'keops' backend not supported.") #Backend == 'keops'
    def __to_numpy__(self, tensor):
        return tensor.cpu().detach().numpy()

def prepare_koopman_fit(db_path, ckpt_path):
    model = DeepGraphKernel.load_from_checkpoint(ckpt_path)
    model.eval()
    logging.info(f"Successfully restored model from {ckpt_path}.")
    configs = model.configs
    
    in_transforms = [schnetpack.transform.CastTo32(), schnetpack.transform.MatScipyNeighborList(cutoff=configs.data.cutoff)]
    dataset = schnetpack.data.ASEAtomsData(str(db_path), transforms=in_transforms)
    logging.info(f"Loaded {len(dataset)} frames from {db_path}.")
    #sampler = StridedSampler(dataset, batch_size = configs.data.prediction_dataset_size, lagtime = configs.data.lagtime, shuffle = False)
    sampler = TimeLaggedSampler(dataset, batch_size = configs.data.prediction_dataset_size, lagtime = configs.data.lagtime, shuffle = configs.training.shuffle)
    dataloader = schnetpack.data.AtomsLoader(dataset, batch_sampler=sampler, num_workers=16, persistent_workers=True)
    #Model
    n_atoms = dataset[0][schnetpack.properties.n_atoms].item()
    #Init and loading model checkpoints
    batch = next(iter(dataloader))
    with torch.no_grad():
        features = model(batch)['scalar_representation']
        phi = features.reshape(configs.data.prediction_dataset_size*2, n_atoms, configs.network.n_final_features)
        phi_X = phi[::2].double().cpu()
        phi_Y = phi[1::2].double().cpu()
    return model, (phi_X, phi_Y)